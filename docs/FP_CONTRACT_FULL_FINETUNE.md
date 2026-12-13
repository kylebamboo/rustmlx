# Floating-point contract: full dense fine-tuning (`rustmlx::finetune`)

This document pins the bit-exact semantics of full-parameter fine-tuning for dense `LlamaModel`
checkpoints (`rustmlx::finetune`), extending [FP_CONTRACT.md](FP_CONTRACT.md) and
[FP_CONTRACT_MODULES_TO_SAVE.md](FP_CONTRACT_MODULES_TO_SAVE.md). Every op is an existing T2 op,
so training and checkpoint round-trips are bit-identical on GPU and CPU and reproducible across
runs.

## Scope and refusals

- **Supported models:** dense decoder `LlamaModel` checkpoints (Llama, Qwen2/Qwen2.5,
  DeepSeek-R1-Distill-Qwen, Qwen3) with float storage weights (`F32`, `BF16`, or `F16`), tied or
  untied `lm_head`, with or without `q/k/v` biases and `q_norm`/`k_norm`, fused or separate
  `qkv`/`gate_up` projections.
- **Refused:**
  - Any model with an attached LoRA adapter (`model.adapter.is_some()`, `Error::InvalidArgument`:
    use `rustmlx::lora::LoraTrainer`) or attached residual steering (`model.steer.is_some()`,
    `Error::InvalidArgument`).
  - Any multimodal checkpoint with `config.language_model_prefix == true` (e.g., Qwen3-VL, where
    non-decoder weights are not loaded into `LlamaModel` and would be dropped on export;
    `Error::Unsupported`).
  - Any quantised (`Linear::Quantized`, `Linear::Gguf`), MoE (`FeedForward::Moe`), hybrid
    (`Mixer::Linear` or `zero_centred_norms`), or non-float weight (`Error::Unsupported`).
  - Flash attention (`model.attn_impl != AttnImpl::Exact`, `Error::Unsupported`).
  - Training runs whose upfront estimated peak memory exceeds the budget (`Error::Unsupported`).

## Upfront memory budget

Before allocating f32 masters or AdamW state, `FullTrainer::new` evaluates
`estimate_memory(model, freeze_embed)`:

```
master_and_optim_bytes = 12 * N                            // f32 master (4) + AdamW m (4) + v (4)
grad_bytes             =  4 * N                            // f32 gradients
accum_bytes            =  4 * N                            // f32 accumulated gradients
update_transient_bytes = 12 * N + trainable_weight_bytes   // new master + new m/v + recast weights
peak_bytes             = 32 * N + model_weight_bytes + trainable_weight_bytes
```

where `N` is total trainable parameter elements, `model_weight_bytes` is the storage bytes of every
resident model weight (a frozen embedding included) and `trainable_weight_bytes` those of the
trainable weights. The `accum_bytes` term covers the accumulate/apply path (`step_accum`), the
largest of the step paths. Activations, which grow with sequence length and batch size, are not
included. If `peak_bytes` exceeds `FullTrainConfig::memory_budget_bytes` (default: 90% of
`min(recommended_working_set, physical_memory)`), `FullTrainer::new` refuses cleanly before
allocating.

## Trainable parameter order

All trainable tensors are ordered deterministically (the order used by `FullTrainer::params()`,
`optim::grad_norm`, and `optim::AdamW`):

1. `embed_tokens.weight` (omitted when `FullTrainConfig::freeze_embed` is `true`; note that on a
   tied model `embed_tokens` is also the output projection, so `freeze_embed` freezes both).
2. For each layer `i = 0..num_layers`:
   - `input_layernorm.weight`
   - `self_attn.qkv`: for `Projections::Fused`, `[w, bias?]`; for `Projections::Separate`,
     `[q.w, q.bias?, k.w, k.bias?, v.w, v.bias?]`
   - `self_attn.q_norm.weight` (if present), `self_attn.k_norm.weight` (if present)
   - `self_attn.o_proj`: `[w, bias?]`
   - `post_attention_layernorm.weight`
   - `mlp.gate_up`: for `Projections::Fused`, `[w, bias?]`; for `Projections::Separate`,
     `[gate.w, gate.bias?, up.w, up.bias?]`
   - `mlp.down_proj`: `[w, bias?]`
3. Final `model.norm.weight`.
4. Untied `lm_head`: `[w, bias?]` (if `model.lm_head.is_some()`).

The projection grouping matches `model`'s loaded layout (`LlamaModel::load` fuses compatible dense
`qkv` and `gate_up` matrices).

## Mixed-dtype f32 master weights

Each trainable tensor `k` has a storage weight `w_model_k` in `LlamaModel` of dtype `dt` (`F32`,
`BF16`, or `F16`) and an f32 master weight `master_k` stored in `FullTrainer`:

1. **Initialisation:** `master_k = f32(w_orig_k)` (exact widening; `R_dt(master_k) == w_orig_k` bit
   for bit).
2. **Forward:** `LlamaModel` reads `w_model_k = R_dt(master_k)` in its storage dtype `dt`.
3. **Backward:** `value_and_grad` differentiates w.r.t. `w_model_k` (dtype `dt`), producing `g_w_k`
   of dtype `dt`. On a tied model, `embed_tokens` receives both its `TakeRows` and `Matmul`
   cotangents summed in `dt` before widening. Each gradient is then widened once:
   `g_master_k = f32(g_w_k)`, which is bit-identical to the VJP of `Cast(F32 -> dt)` in
   `rustmlx::grad`.
4. **Optimizer step and install:** `grad_norm(g_masters)` and `AdamW::step(masters, g_masters)` run
   in f32 (`new_master_k`), recast `new_w_k = R_dt(new_master_k)` (or clone when `dt == F32`), and
   evaluate `[new_masters, new_ws, loss, norm, opt.state()]` in a single `eval` call. On success,
   `new_ws` are installed atomically into `model` and `FullTrainer` updates its masters, installed
   weight handles, and optimizer state. On any error neither `model` nor `FullTrainer` changes.
5. **Gradient accumulation:** identical to `LoraTrainer` — each micro-batch differentiates
   `batch_nll_sum`, widens every `g_w_k` to f32 once, accumulates in f32 in micro-batch order, and
   scales once by `div(1, f32(n))` at `apply()`. Model weights are verified against the trainer's
   installed weight handles before every `step`, `step_batch`, `accumulate`, and `apply`.

## Hugging Face safetensors checkpoint export

`save_safetensors` / `save_checkpoint` streams dense weights one tensor at a time in Hugging Face
layout with metadata `{"format": "pt"}`, splitting any fused `qkv` (`q_proj`, `k_proj`, `v_proj`)
and `gate_up` (`gate_proj`, `up_proj`) weights and biases back into separate contiguous tensors
under `model.`. When total tensor bytes exceed the shard limit (default 4 GiB, under Hugging Face's
5 GB default), tensors are written to temporary shard files and a temporary
`model.safetensors.index.json` first. Shards are renamed to names no existing file uses (the
standard `model-0000i-of-0000n.safetensors`, or those names plus a `-g<id>` generation suffix when
a file of that name exists), so the previous checkpoint is never overwritten; renaming the index is
the single commit point, and old shards are deleted only after the new index is in place. Existing
shards containing un-exported tensors are refused so non-decoder weights can never be deleted.
Reloading a saved checkpoint via `LlamaModel::load` reproduces the trained model's logits bit for
bit on GPU and CPU.

### Crash safety

"Weight files" are `model*.safetensors` and `model.safetensors.index.json`; other files (config,
tokenizer, hidden temporaries) do not count. A save into `out_dir` is guaranteed crash-safe only
from these states:

| State | `out_dir` holds | Commit point |
|---|---|---|
| Empty | nothing (or no weight files) | rename of `model.safetensors` or of the index |
| Single | exactly one `model.safetensors`, no index | rename of `model.safetensors` (single-file save) or of the new index (sharded; the old file wins until the index exists) |
| Indexed | a complete index (it parses, names only `model-*.safetensors` files without path separators, and all of them exist) and exactly the shards it names | removal of the old index (single-file save) or rename of the new index (sharded save under names no existing file uses) |

Crash-safe means that killing the process at any point leaves a directory that `LlamaModel::load`
reads as either the complete previous checkpoint or the complete new one, never a mix (from Empty
there is no previous checkpoint: until the commit, loading fails; staged shards are renamed last to
first, so a partial set never contains shard 1 with `embed_tokens`). Every other
state is refused with `Error::Unsupported` before anything is created or written: weight files
without an index (mlx-lm style shards, or several files), an unreadable or stale index, an index
that names `model.safetensors` or an invalid file name, and weight files the index does not name.
Save into a new directory instead. A crash can leave unreferenced shards or hidden temporaries
beside the checkpoint that loads; the next save ignores hidden temporaries, and only unreferenced shards make
it refuse the directory until they are removed.
Removing old shards after the commit is best-effort.

`save_checkpoint` validates the model, `out_dir` and that its metadata sources are readable
before creating `out_dir`, stages the
metadata files under temporary names and renames each one only after the weights commit. An
`Error::Io` whose message starts with "weights committed" means the new weights are in place but
some metadata files were not updated; a crash between the weight commit and those renames can
likewise leave the previous `config.json` or tokenizer files beside the new weights. Any other
`Err` leaves the previous checkpoint as the one that loads.
