# Floating-point contract: LoRA dropout (`rustmlx::lora`)

This document pins the bit-exact semantics of `LoraConfig::dropout` (`lora_dropout` in PEFT
`adapter_config.json`), extending the "LoRA" section of [FP_CONTRACT.md](FP_CONTRACT.md).
Every op in the dropout graph is an existing T2 op (`random::uniform`, `compare`, `mul`,
`where`), so training with dropout is bit-identical on GPU and CPU and reproducible across runs.

## Parameters and validation

- `dropout: f64` must be finite and in `[0.0, 1.0)`; any other value (NaN, negative, `>= 1.0`)
  is rejected with `Error::InvalidArgument`.
- **Host rounding (once, in f64):**
  - `p = f32(dropout)` (single RNE rounding to f32). If `p >= 1.0` (i.e. `dropout >= 1.0 - 2^-25`),
    it is rejected with `Error::InvalidArgument` (otherwise `u >= 1.0` would drop 100% of entries).
  - `inv_keep = f32(1.0_f64 / (1.0_f64 - dropout))` (IEEE f64 subtraction and division, single
    RNE rounding to f32; rejected unless finite and normal).
- **Exact zero identity:** when `p == 0.0` or `p` is f32-subnormal (`|p| < 2^-126`, which
  bit-flushed comparisons treat as `+0.0`), dropout is inactive: no RNG, comparison, scale, or
  `where` node enters the graph, and every bit equals the no-dropout LoRA graph.

## Deterministic key schedule

- **Domain separation from A initialisation:**
  `dropout_seed = config.seed ^ 0x4452_4F50_4F55_5400_u64` (so dropout masks never reuse the
  Philox stream of `A`'s uniform initialisation).
- **Per-layer, per-module, per-step key:** for block `i`, module `m` (`Module::index()`),
  optimizer step `step` (`u32`, starting at `0` for each `LoraTrainer`), and micro-batch index
  `mb` (`u32`, `0` for `step`/`step_batch`, `0..N` in call order for `accumulate`/`step_accum`):
  ```text
  base_key = Key::new(dropout_seed).fold_in(i as u32).fold_in(m.index() as u32)
  key      = base_key.fold_in(step).fold_in(mb)
  ```
- **Trainer step advancement:** `LoraTrainer` increments `step` by 1 only after a successful
  optimizer update (`step`, `step_batch`, `apply`). A failed step or `discard()` leaves `step`
  unchanged. (Exceeding `u32::MAX` steps returns `Error::Unsupported`.)

## Forward and backward graph

During training (inside `LoraTrainer::step`, `step_batch`, `accumulate`, or
`lora::loss_with_dropout`), for an adapted layer with widened input `x32 = f32(x)` and active
dropout `(p, inv_keep, key)`:

1. `u = random::uniform(key, x32.shape())` — Philox-4x32-10, f32 in `(0, 1)` (FP_CONTRACT "Sampling").
2. `keep = compare_ge(u, scalar(p))` — bit-flushed comparison (`CompareOp::Ge`).
3. `scaled = mul(x32, scalar(inv_keep))` — f32 multiplication (`ops::mul`).
4. `x_drop = where(keep, scaled, scalar(+0.0))` — dropped elements become exact `+0.0`.
5. The rest of `LoraLayer::apply` runs on `x_drop`:
   `h = x_drop @ A^T`, `u_b = h @ neg(B)^T`, `d = mul(u_b, scale)`, `y = R_dt(sub(f32(base), d))`.

- **Backward:** standard reverse-mode VJP of `where`, `mul`, and `matmul` (dropped entries get
  zero cotangent; kept entries get `inv_keep`-scaled cotangent; `u` and `keep` are constants).
- **Inference:** `LlamaModel::forward`, `generate_*`, and plain `lora::loss` / `batch_loss`
  never apply dropout, matching PEFT's `inference_mode: true`.
- **`B = 0` identity:** even with active dropout, `x_drop` is finite whenever `|x| * inv_keep <= f32::MAX`,
  so `h @ neg(0)^T = +0` and `y == base` bit for bit (including `-0` preservation).
- **Padded batches:** with `p > 0`, `uniform(key, [B, W, in])` indexes linearly across the
  flattened tensor, so batch width `W` affects masks for sequences `b >= 1` while remaining
  bit-identical on GPU, CPU, and reruns. With `p == 0`, the padded-batch == single-sequence
  identity is untouched.

## PEFT files

`adapter_config.json` reads and writes `lora_dropout` (written as integer `0` when `0.0`, else
its f64 JSON value). Loaded adapters store `config.dropout`, which is inactive during inference
and active if training continues via `LoraTrainer`.
