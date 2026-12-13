# FP Contract: Ordinary (Non-Quantised) LoRA Merging, Export & MoE Interop

Companion to [FP_CONTRACT.md](FP_CONTRACT.md) ("LoRA"), [FP_CONTRACT_MODULES_TO_SAVE.md](FP_CONTRACT_MODULES_TO_SAVE.md),
[FP_CONTRACT_MOE_LORA.md](FP_CONTRACT_MOE_LORA.md), and [FP_CONTRACT_FULL_FINETUNE.md](FP_CONTRACT_FULL_FINETUNE.md).

Pins the exact arithmetic, fail-closed preconditions, and file layouts for:
1. Folding a [`rustmlx::lora::LoraAdapter`] into a dense float (`F32`, `BF16`, or `F16`) [`LlamaModel`]
   (`LoraAdapter::merge_into`, `LoraAdapter::merge_attached`) — the `rustmlx` twin of Hugging Face PEFT's
   `PeftModel.merge_and_unload()` and Unsloth's `save_method = "merged_16bit"`.
2. Exporting a merged dense checkpoint (`lora::save_merged_checkpoint` / `finetune::save_checkpoint`).
3. Loading official Hugging Face dense per-expert MoE safetensors (`mlp.experts.{e}.{gate,up,down}_proj.weight`)
   and exchanging PEFT 2-D per-expert LoRA adapters (`mlp.experts.{e}.{gate,up,down}_proj.lora_{A,B}.weight`).

Every merge operation is an ordinary `Array` graph evaluated on `model.device`, so **`Device::Gpu` and
`Device::Cpu` produce identical merged weight bits and identical post-merge logits on every run**.

---

## 1. Fail-Closed Preconditions & Atomicity

1. **Dense float weights required:**
   - Every weight in `model` must be a dense floating-point tensor (`Linear::Dense` or `Experts::Dense` with
     `Dtype::F32`, `Dtype::BF16`, or `Dtype::F16`).
   - If any weight in `model` is MLX affine-quantised (`Linear::Quantized` / `Experts::Quantized`) or GGUF
     block-quantised (`Linear::Gguf` / `Experts::Gguf`), if `model` is a `Qwen4` or `Llama 4` GGUF model, or if
     `target_dtype` is non-float (`Dtype::U32`), merging fails closed with `Error::Unsupported` naming the
     offending module before mutating `model`.
2. **Adapter-to-model compatibility & `modules_to_save` ownership:**
   - `adapter.check_lora_layers(model)` must succeed (matching layer count, projection dimensions, and device).
   - If `model.adapter` currently has **installed** `modules_to_save` weights from a *different* adapter,
     `adapter.merge_into(model, target_dtype)` returns `Error::InvalidArgument` (telling the caller to call
     `LoraAdapter::detach_from` first, or `LoraAdapter::merge_attached` to merge the attached adapter itself).
3. **Atomicity:**
   - Every merged weight tensor (and any `target_dtype`-cast untargeted tensor) is constructed and evaluated
     in a single `crate::eval` batch **before** any field of `model` is mutated.
   - On success, all updated tensors are installed and `model.adapter` is set to `None`. On any error,
     `model` and `model.adapter` remain completely unchanged.

---

## 2. Per-Projection Merge Arithmetic

Let `R_dt(v)` denote IEEE-754 round-to-nearest-even to floating-point dtype `dt`.

### 2.1 Dense 2-D linear projection (`Linear::Dense { w, bias }`)
Given frozen dense weight `W` (`[out, in]` of dtype `dt_w`), optional dense `bias` (`[out]` of dtype `dt_b`),
`LoraLayer { a: A, b: B, scale: s }` (`A: [r, in]` in `f32`, `B: [out, r]` in `f32`, `s: f32`), and output
dtype `dt_out = target_dtype.unwrap_or(dt_w)`:

1. `ba = matmul(B, A)` (`[out, in]` in `f32`, computed by the contract's T2 dense `try_matmul`: one
   `f32` FMA chain over inner dimension `r` from `+0.0`, matching §2.3).
2. `delta = mul(ba, s)` (`[out, in]` in `f32`, `BinaryOp::Mul` by `f32` scalar `s`).
3. `w32 = add(f32(W), delta)` (`[out, in]` in `f32`, exact widening `f32(W)` followed by `BinaryOp::Add`).
4. `W_merged = R_{dt_out}(w32)` (`try_astype(dt_out)?.try_contiguous()`).
5. `bias_merged`: unchanged when `target_dtype.is_none()`, else `R_{dt_out}(bias)`.

For an **untargeted** dense projection: when `target_dtype.is_none()`, `W` and `bias` are untouched (zero
buffer copy); when `target_dtype == Some(dt_out)`, `W` and `bias` are cast via `R_{dt_out}(...)` if their
dtype differs from `dt_out`.

### 2.2 Fused projections (`Projections::Fused { layer, sizes }`)
For fused QKV (`[q, k, v]`) or MLP (`[gate, up]`) projections of row sizes `[s_0, s_1, ...]`:
- Slice `W` along axis `0` into `[start_j .. start_j + s_j]`.
- For each slice `j`: if slice `j` carries a `LoraLayer`, compute `W_j'` by §2.1; otherwise keep `W_j`
  (or `R_{dt_out}(W_j)` when `target_dtype == Some(dt_out)`).
- Concatenate `[W_0', W_1', ...]` along axis `0` into a contiguous `[sum s_j, in]` array. Because `B @ A`,
  `mul`, `add`, and `R_{dt_out}` act row-by-row on the leading axis, each merged slice row is **bit-identical**
  to merging an unfused `Projections::Separate` layer.

### 2.3 Dense packed MoE experts (`Experts::Dense { w: [E, out, in] }`)
Given dense 3-D expert weight `W` (`[E, out, in]` of dtype `dt_w`) and 3-D `LoraLayer` (`A: [E, r, in]` in `f32`,
`B: [E, out, r]` in `f32`, `s: f32`), with `dt_out = target_dtype.unwrap_or(dt_w)`:
1. `ba = matmul(B, A)` (`[E, out, in]` in `f32`; batched 3-D `try_matmul`, where each expert plane `e in 0..E`
   runs the identical 2-D T2 `B[e] @ A[e]` FMA chain).
2. `delta = mul(ba, s)` (`[E, out, in]` in `f32`).
3. `W_merged = R_{dt_out}(add(f32(W), delta))` (`[E, out, in]` in `dt_out`, contiguous).

### 2.4 `modules_to_save` and Model-Wide `target_dtype` Conversion
- Each `SavedModule` in `adapter.saved` writes `R_{dt_s}(master)` into its model slot, where
  `dt_s = target_dtype.unwrap_or(s.target_dtype)` (`master` is `f32`).
- When `target_dtype == Some(dt_out)` is given, untargeted dense linear layers, `embed_tokens`, `lm_head`, and
  standard `RmsNorm` weights are cast to `dt_out`. On Qwen3.5 hybrid models:
  - Zero-centred norms (`zc_raw = Some(raw)`) cast `raw' = R_{dt_out}(raw)` and recompute effective `weight = f32(raw') + 1.0` (`f32`, as `LlamaModel::load` constructs it).
  - `linear_attn.conv1d` casts `conv_w' = R_{dt_out}(conv_w)` and recomputes `conv_taps(&conv_w')`;
    `linear_attn.dt_bias` casts `dt_bias_raw' = R_{dt_out}(dt_bias_raw)` and recomputes `dt_bias = f32(dt_bias_raw')`;
    `linear_attn.{A_log, norm}` keep their stored `f32` precision (matching published Qwen3.5 `bf16` checkpoints).

---

## 3. Relationship Between Unmerged and Merged Forward Passes

- **At `B == 0` and `target_dtype == None`:** `ba = +0.0`, `delta = +0.0`, and `R_{dt_w}(f32(W) + 0.0)`
  preserves every finite value of `W` (turning `-0.0` weight entries, if any, into `+0.0`), leaving model
  logits bit-identical for all non-`-0` weights.
- **In `F32` (`dt_w = dt_out = F32`):** Unmerged `(x @ W^T) - ((x @ A^T) @ (-B)^T) * s` and merged
  `x @ (W + (B @ A) * s)^T` evaluate mathematically equal bilinear forms in different parenthesisations,
  agreeing within `LOGIT_TOL = 1e-5` row-normalised (`~2e-7` measured on the PEFT Qwen3 fixtures;
  [LORA_INTEROP.md](LORA_INTEROP.md) §3).
- **In `BF16` / `F16` (`dt_w = dt_out = BF16 | F16`):** Merging rounds `f32(W) + (B @ A) * s` once onto the
  16-bit weight grid (just as PyTorch/PEFT's `PeftModel.merge_and_unload()` does on a `bf16` model), whereas
  the unmerged forward adds the `f32` LoRA branch `(x @ A^T) @ B^T * s` in activation space before rounding
  to `dt`. Consequently, `rustmlx` merged `bf16` logits agree closely with PyTorch/PEFT's `bf16`
  `merge_and_unload()`, while running at full unadapted base-model speed with zero LoRA dispatches.

---

## 4. Official Hugging Face Dense MoE Safetensors & PEFT Per-Expert Adapter Interop

1. **Loading official Hugging Face per-expert MoE safetensors (`SparseMoe::load`):**
   - Alongside `mlx-lm`'s packed 3-D `{p}.switch_mlp.{gate,up,down}_proj.weight` (`[E, out, in]`),
     `SparseMoe::load` accepts standard Hugging Face per-expert 2-D dense float tensors
     `{p}.experts.{0..E}.{gate,up,down}_proj.weight` (`[out, in]`, unquantised float, matching shape and dtype
     across all `0..E` experts), stacking them once in ascending expert index order `e = 0, 1, ..., E - 1`
     into `Experts::Dense { w: [E, out, in] }`.
   - Quantised per-expert 2-D tensors (`experts.{e}.*.scales`) or missing/mixed layouts (both `switch_mlp.*`
     and `experts.0.*` present, or an expert index missing) fail closed (`Error::Unsupported` / `Error::Format`).
2. **Exporting dense MoE safetensors (`finetune::save_safetensors` / `save_checkpoint`):**
   - When `src_dir` contains packed `switch_mlp.gate_proj.weight`, `save_checkpoint` preserves `{p}.switch_mlp.{gate,up,down}_proj.weight` (`[E, out, in]`).
   - Otherwise (standard Hugging Face `src_dir` or `save_safetensors` without `src_dir`), dense MoE layers
     export `{p}.gate.weight` (router), per-expert 2-D `{p}.experts.{e}.{gate,up,down}_proj.weight` for
     `e in 0..E`, and optional `{p}.shared_expert.{gate,up,down}_proj.weight` + `{p}.shared_expert_gate.weight`.
3. **PEFT 2-D per-expert LoRA adapter load & opt-in save (`LoraAdapter::load` / `save_peft`):**
   - `LoraAdapter::load` / `load_into` accepts **either** `rustmlx`'s packed 3-D
     `...mlp.switch_mlp.{gate,up,down}_proj.lora_{A,B}.weight` (`[E, r, in]`, `[E, out, r]`) **or** Hugging Face
     PEFT's standard 2-D per-expert `...mlp.experts.{e}.{gate,up,down}_proj.lora_{A,B}.weight` (`[r, in]`,
     `[out, r]` for every `e in 0..E`, with uniform rank/alpha across the `E` experts of a projection),
     stacking `e = 0..E` into `LoraLayer` (`f32`, contiguous). Mixing `switch_mlp.*` and `experts.{e}.*` for the
     same projection, missing any expert `0..E`, or non-uniform per-expert ranks (`rank_pattern` targeting one
     expert index differently from another) fails closed (`Error::Format` / `Error::Unsupported`).
   - `LoraAdapter::save_peft(dir)` writes 2-D per-expert `...mlp.experts.{e}.{gate,up,down}_proj.lora_{A,B}.weight`
     tensors and leaf/Hugging Face `target_modules` (`mlp.experts.{e}.{gate,up,down}_proj`) so an MoE expert
     adapter trained in `rustmlx` loads directly into Python `peft.PeftModel.from_pretrained` / Unsloth.
