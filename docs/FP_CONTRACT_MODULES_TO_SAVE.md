# Floating-point contract: `modules_to_save` alongside LoRA (`rustmlx::lora`)

This document pins the bit-exact semantics of training full-rank decoder modules (`modules_to_save`:
RMSNorm weights and untied dense `lm_head`) alongside LoRA adapters, extending the "LoRA" section
of [FP_CONTRACT.md](FP_CONTRACT.md). Every op is an existing T2 op, so training and inference are
bit-identical on GPU and CPU and reproducible across runs.

## Supported modules

- **Decoder norms:** `input_layernorm`, `post_attention_layernorm`, `q_norm`, `k_norm` (when
  present on the model), and final `norm` (`model.norm`), matched by leaf name or full path
  (`model.layers.{i}.input_layernorm`, `model.norm`, etc.).
- **Output head:** untied dense `lm_head` (`model.lm_head` is `Some(Linear::Dense { bias: None, .. })`).
- **Refused (`Error::Unsupported`):** `embed_tokens`, tied `lm_head` (`model.lm_head.is_none()`),
  quantised or GGUF `lm_head`, `lm_head` with a bias, norm `modules_to_save` on any hybrid model
  (`config.hybrid.is_some()`, whether zero-centred HF or 1+w GGUF/MLX), and unknown/non-decoder
  module names.

## Mixed-dtype f32 master weights

Each selected module `k` has a base weight `w_orig` of storage dtype `dt` (`F32`, `BF16`, or `F16`)
and an f32 master weight `master` stored in `LoraAdapter`:

1. **Initialisation:** `master = f32(w_orig)` (exact widening; `R_dt(master) == w_orig` bit for
   bit, so freshly attaching `modules_to_save` leaves every logit unchanged).
2. **Forward:** `LlamaModel` reads `w_model = R_dt(master)` directly in its original dtype `dt`
   (no extra cast during inference; bit-identical to dense inference).
3. **Backward:** `value_and_grad` differentiates w.r.t. `w_model` (dtype `dt`), producing `g_w`
   of dtype `dt`. The master gradient is `g_master = f32(g_w)` (exact widening, bit-identical to
   the VJP of `Cast(F32 -> dt)` in `rustmlx::grad`).
4. **Parameter order:** for `grad_norm`, `AdamW`, and `LoraAdapter::params()`:
   all LoRA `A`/`B` tensors in their existing fixed order, followed by every saved module's f32
   master weight in fixed order: for each layer `i = 0..num_layers`,
   `(input_layernorm, post_attention_layernorm, q_norm, k_norm)`, then final `norm`, then `lm_head`.
5. **Optimizer step:** `AdamW` updates `master` in f32 (`new_master`), and `new_w = R_dt(new_master)`
   is evaluated in the same `eval` call and installed into `LlamaModel`. On error neither the
   adapter, the optimizer, nor the model's weights change.
6. **Gradient accumulation:** each micro-batch widens `g_w` to f32 once and accumulates in f32 in
   micro-batch order, scaled once by `div(1, f32(n))` at `apply()`.

## PEFT files and fail-closed loading

- `adapter_config.json`: `"modules_to_save"` is written as `null` when empty, or as a JSON string
  array (using the model's decoder prefix for full paths and expanding bare `"norm"` to
  `"{prefix}norm"` so PEFT's `key.endswith(target)` matches only the final norm; see
  [LORA_INTEROP.md](LORA_INTEROP.md)).
- `adapter_model.safetensors`: saved modules are stored as f32 tensors under PEFT 0.22.0's naming
  (`docs/LORA_INTEROP.md`): `base_model.model.{prefix}layers.{i}.input_layernorm.weight`,
  `...post_attention_layernorm.weight`, `...self_attn.q_norm.weight`, `...self_attn.k_norm.weight`,
  `base_model.model.{prefix}norm.weight`, and `base_model.model.lm_head.weight`.
- **Fail-closed installation and restoration:** `LoraAdapter::load_into(dir, &mut model)` restores
  any previously attached adapter's original base weights first, then loads the new adapter and
  installs `R_dt(master)` into `model` (so loading a plain LoRA adapter after a `modules_to_save`
  adapter restores the base norms/`lm_head` bit for bit). `LoraAdapter::detach_from(&mut model)`
  detaches the adapter and restores original base weights (slots whose installed weight is not in
  `model`, such as a clone attached without `install_into`, are dropped without restoring).
  `install_into(model)` installs and attaches, detaching (and restoring) any attached adapter
  first, so an installed adapter is always `model.adapter` (take it out only transiently, e.g.
  around `set_params_into`, which refuses an adapter not installed in `model`). Re-installing an
  installed adapter keeps its recorded originals, and `LoraAdapter::new` with `modules_to_save`
  refuses while `model.adapter` has installed saved weights (they would be captured as the base). `LoraAdapter::load(dir, &model)`
  (immutable `&LlamaModel`) refuses any adapter with `modules_to_save` (`Error::InvalidArgument`),
  and `check_model` refuses to run a forward if `model`'s weights do not match the adapter's
  installed weights.
