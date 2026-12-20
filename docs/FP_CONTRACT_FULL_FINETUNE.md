# Floating-point contract: full dense fine-tuning (`rustmlx::finetune`)

This document pins the bit-exact semantics of full-parameter fine-tuning for dense `LlamaModel`
checkpoints (`rustmlx::finetune`), extending [FP_CONTRACT.md](FP_CONTRACT.md) and
[FP_CONTRACT_MODULES_TO_SAVE.md](FP_CONTRACT_MODULES_TO_SAVE.md). Every op is an existing T2 op,
so training and checkpoint round-trips are bit-identical on GPU and CPU and reproducible across
runs.

## Scope and refusals

- **Supported models:** dense decoder `LlamaModel` checkpoints (Llama, Qwen2/Qwen2.5,
  DeepSeek-R1-Distill-Qwen, Qwen3, and dense hybrid Qwen3.5 with `GatedDeltaNet` linear-attention
  layers, gated softmax attention, and zero-centred or `1+w` RMSNorms) with float storage weights
  (`F32`, `BF16`, or `F16`), tied or untied `lm_head`, with or without `q/k/v` biases and
  `q_norm`/`k_norm`, fused or separate projections, under either a plain (`model.`) or multimodal
  (`config.language_model_prefix == true`, e.g. `model.language_model.`) decoder prefix. Mistral
  (the v0.1 sliding window included: the training forward applies it as inference does) and
  Phi-4 (`Phi3ForCausalLM`, fused `qkv_proj` / `gate_up_proj`) are dense decoders of this shape
  and pass the same checks, but no test trains them.
- **Refused:**
  - Any model with an attached LoRA adapter (`model.adapter.is_some()`, `Error::InvalidArgument`:
    use `rustmlx::lora::LoraTrainer`) or attached residual steering (`model.steer.is_some()`,
    `Error::InvalidArgument`).
  - `save_safetensors` / `save_safetensors_sharded` on a multimodal checkpoint with
    `config.language_model_prefix == true` (`Error::Unsupported`: `LlamaModel` does not hold
    non-decoder weights; use `save_checkpoint(model, src_dir, out_dir)`, which streams non-decoder
    tensors from `src_dir` so no weights are dropped).
  - Any quantised (`Linear::Quantized`, `Linear::Gguf`), MoE (`FeedForward::Moe`), GGUF-layout
    linear attention (`A` without `A_log`, or tiled `out_proj`), or non-float weight
    (`Error::Unsupported`).
  - Qwen4, Llama 4, Inkling 2, Muse-Glimmer and Gemma 4 models, and `--f32-residual` GGUF models
    (`Error::Unsupported`).
  - Flash attention (`model.attn_impl != AttnImpl::Exact`) or a non-exact `ExecMode` / `MatmulImpl`
    (`Error::Unsupported`).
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
   - Token mixer:
     - For `Mixer::Attention` (gated or ungated):
       - `self_attn.qkv`: for `Projections::Fused`, `[w, bias?]`; for `Projections::Separate`,
         `[q.w, q.bias?, k.w, k.bias?, v.w, v.bias?]`
       - `self_attn.q_norm.weight` (if present), `self_attn.k_norm.weight` (if present)
       - `self_attn.o_proj`: `[w, bias?]`
     - For `Mixer::Linear` (`GatedDeltaNet`):
       - `linear_attn.proj` (`in_proj_qkv`, `in_proj_z`, `in_proj_b`, `in_proj_a`): for
         `Projections::Fused`, `[w, bias?]`; for `Projections::Separate`,
         `[p_0.w, p_0.bias?, ..., p_3.w, p_3.bias?]`
       - `linear_attn.conv1d.weight` (`[C, K]`)
       - `linear_attn.dt_bias` (`[Hv]`)
       - `linear_attn.A_log` (`[Hv]`)
       - `linear_attn.norm.weight` (`[Dv]`)
       - `linear_attn.out_proj`: `[w, bias?]`
   - `post_attention_layernorm.weight`
   - `mlp.gate_up`: for `Projections::Fused`, `[w, bias?]`; for `Projections::Separate`,
     `[gate.w, gate.bias?, up.w, up.bias?]`
   - `mlp.down_proj`: `[w, bias?]`
3. Final `norm.weight`.
4. Untied `lm_head`: `[w, bias?]` (if `model.lm_head.is_some()`).

The projection grouping matches `model`'s loaded layout (`LlamaModel::load` fuses compatible dense
`qkv`, `in_proj_{qkv,z,b,a}`, and `gate_up` matrices).

## Mixed-dtype f32 master weights

Each trainable tensor `k` has a checkpoint-representation storage weight `w_raw_k` of dtype `dt`
(`F32`, `BF16`, or `F16`) and an f32 master weight `master_k` stored in `FullTrainer`, bit-identical
to differentiating an explicit forward graph starting from `w_raw_k = R_dt(master_k)`:

1. **Initialisation:** `master_k = f32(w_raw_k)` (exact widening; `R_dt(master_k) == w_raw_k` bit
   for bit, and all derived f32 runtime forms match load bit for bit).
2. **Forward:** `LlamaModel` reads `w_raw_k` directly (or its exact load-time f32 derived form on
   hybrid Qwen3.5 layers: `w_eff = f32(w_raw) + 1.0` on zero-centred `RmsNorm`s, `taps[j] =
   f32(w_raw[:, j])` on `conv1d.weight`, `dt_bias = f32(w_raw)`, and `neg_a = -exp(f32(w_raw))` on
   `A_log`, adding zero inference dispatches).
3. **Backward:** `value_and_grad` differentiates w.r.t. the forward leaves and maps each cotangent
   through the exact VJP of `w_raw_k -> forward_leaf` and `Cast(F32 -> dt)`:
   - Direct `dt` leaves: `g_master_k = f32(g_w_k)` (on a tied model, `embed_tokens` sums its
     `TakeRows` and `Matmul` cotangents in `dt` before widening).
   - Zero-centred `RmsNorm` (`w_eff = f32(w_raw) + 1.0`): `g_master_k = f32(R_dt(g_eff))`.
   - `GatedDeltaNet` `conv1d.weight` (`taps[j] = f32(w_raw[:, j])`): `g_f32 =
     concat_1(g_tap[0..K])` (`[C, K]`), `g_master_k = f32(R_dt(g_f32))`.
   - `GatedDeltaNet` `dt_bias` (`f32(w_raw)`): `g_master_k = f32(R_dt(g_dt_bias))`.
   - `GatedDeltaNet` `A_log` (`neg_a = -exp(f32(w_raw))`): `g_f32 = (-g_neg_a) * exp(f32(w_raw))`,
     `g_master_k = f32(R_dt(g_f32))`.
4. **Optimizer step and install:** `grad_norm(g_masters)` and `AdamW::step(masters, g_masters)` run
   in f32 (`new_master_k`), recast `new_raw_k = R_dt(new_master_k)` (or clone when `dt == F32`) plus
   any derived runtime tensors (`f32(new_raw) + 1.0`, `conv_taps`, `f32(new_raw)`,
   `-exp(f32(new_raw))`), and evaluate `[new_masters, new_raws, derived, loss, norm, opt.state()]`
   in a single `eval` call. On success, the updated storage and derived weights are installed
   atomically into `model` and `FullTrainer` updates its masters, installed handles, and optimizer
   state. On any error neither `model` nor `FullTrainer` changes.
5. **Gradient accumulation:** identical to `LoraTrainer` — each micro-batch differentiates
   `batch_nll_sum`, computes `g_master_k` in f32 once, accumulates in f32 in micro-batch order, and
   scales once by `div(1, f32(n))` at `apply()`. Both raw and derived model weight handles are
   verified before every `step`, `step_batch`, `accumulate`, and `apply`.

## Hugging Face safetensors checkpoint export

`save_safetensors` / `save_checkpoint` streams dense weights one tensor at a time in Hugging Face
layout with metadata `{"format": "pt"}` under `model`'s loaded decoder prefix (`model.` or
`model.language_model.`, etc.), splitting any fused `qkv` (`q_proj`, `k_proj`, `v_proj`),
`in_proj_{qkv,z,b,a}`, and `gate_up` (`gate_proj`, `up_proj`) weights and biases back into separate
contiguous tensors, and writing zero-centred norms (`w_raw`), `conv1d.weight` (in its original file
shape), `dt_bias`, and `A_log` in their stored checkpoint dtypes. On `save_checkpoint(model,
src_dir, out_dir)`, if `src_dir` contains safetensors weights (required when
`config.language_model_prefix == true`), any non-decoder tensors in `src_dir` (such as
`model.visual.*` or `mtp.*`) are streamed verbatim after the decoder tensors so multimodal and MTP
weights are preserved bit for bit. When total tensor bytes exceed the shard limit (default 4 GiB, under Hugging Face's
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
