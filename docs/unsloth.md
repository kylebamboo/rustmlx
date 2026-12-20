# Unsloth and PEFT adapters

rustmlx and Unsloth (or Hugging Face PEFT) exchange **LoRA adapter files**. Unsloth does not call
rustmlx and rustmlx does not call Unsloth; the interop is the file format. Unsloth saves its LoRA
adapters with PEFT's own `save_pretrained`, so an adapter from either one is a PEFT adapter:

```
my-adapter/
  adapter_config.json          r, lora_alpha, target_modules, use_rslora, ...
  adapter_model.safetensors    base_model.model.<module path>.lora_A.weight / .lora_B.weight
```

The facts behind this, with PEFT and Unsloth versions and source references, are in
[LORA_INTEROP.md](LORA_INTEROP.md). That file is the single source; this page is how to use it.

## An Unsloth (or PEFT) adapter in rustmlx

1. Use the **same base model** the adapter was trained on: the same Hugging Face checkpoint as a model
   directory, or a GGUF made from it.
2. Run: `rustmlx generate --adapter my-adapter <model> "<prompt>"`, or in code
   `rustmlx::lora::LoraAdapter::load_into("my-adapter", &mut model)?` (handles both plain LoRA
   and supported `modules_to_save`; plain `LoraAdapter::load` loads LoRA-only adapters).

What loads:
- plain LoRA, rsLoRA, `rank_pattern` / `alpha_pattern` (module-name keys only, see
  [LORA_INTEROP.md](LORA_INTEROP.md) §2);
- DoRA (`use_dora: true`, `lora_magnitude_vector`) and IA³ (`peft_type: "IA3"`, `ia3_l`,
  `feedforward_modules`);
- `layers_to_transform`, which Unsloth often sets;
- `target_modules` as leaf names, full paths, or `"all-linear"`;
- `modules_to_save` for decoder RMSNorms (`input_layernorm`, `post_attention_layernorm`, `q_norm`,
  `k_norm`, `norm`) and untied dense `lm_head` via `LoraAdapter::load_into`;
- PEFT/Unsloth 2-D per-expert MoE adapters (`mlp.experts.{0..E}.{gate,up,down}_proj`, when every
  expert `0..E-1` of an adapted projection is targeted with a uniform rank across experts);
- shared-expert adapters (`mlp.shared_expert.{gate,up,down}_proj`; the `mlp.shared_experts.` and
  `feed_forward.shared_expert(s).` spellings are canonicalised to it) on models with a shared expert.

What is refused, with a clear error rather than wrong output:
- unsupported `modules_to_save` entries (`embed_tokens`, tied, quantised or biased `lm_head`, and
  norms on Qwen3.5 hybrids, Qwen4, Muse-Glimmer and Gemma 4);
- a string (regex) `target_modules` other than `"all-linear"`, and `rank_pattern` /
  `alpha_pattern` keys that use regex syntax beyond `.` and a leading `^`;
- `fan_in_fan_out`;
- adapters whose initialisation needs a modified base (PiSSA, OLoRA, CorDA, LoftQ);
- partial per-expert subsets (only some experts `e` adapted), the router (`mlp.gate`) and
  `shared_expert_gate`.
  (On MoE models, `LoraAdapter::save` writes packed 3-D `switch_mlp.{gate,up,down}_proj` keys by
  default; pass `--peft-experts` to `rustmlx lora-train` or call `LoraAdapter::save_peft` to emit standard
  2-D `mlp.experts.{0..E}.*` keys for PEFT/Unsloth — see
  [FP_CONTRACT_LORA_MERGE.md](FP_CONTRACT_LORA_MERGE.md) and
  [FP_CONTRACT_MOE_LORA.md](FP_CONTRACT_MOE_LORA.md).)

## A rustmlx adapter (or merged checkpoint) in Unsloth or PEFT

`rustmlx lora-train` (or `LoraAdapter::save`, and `LoraAdapter::save_peft` / `--peft-experts` for MoE expert
adapters) writes PEFT's layout and `adapter_config.json` fields, including `base_model_name_or_path`.
Load it with `PeftModel.from_pretrained(base, "my-adapter")`, or with Unsloth's loader on the same
base model.

On a dense `bf16`/`f16`/`f32` safetensors base model (including official Hugging Face per-expert
`mlp.experts.{0..E}.*` MoE checkpoints), `rustmlx lora-merge` (`--base ... --adapter ... --out ...`)
or `rustmlx lora-train --save-merged DIR` (`lora::save_merged_checkpoint`) merges `W + (B @ A) * scale` into
a standalone Hugging Face safetensors directory (matching `PeftModel.merge_and_unload()`, verified
against PyTorch + PEFT in `tests/peft_interop.rs`) that `transformers.AutoModelForCausalLM`, vLLM,
Unsloth (`merged_16bit`), or `rustmlx` (`LlamaModel::load`, `quantize`) load directly with no
adapter attached.

## How close the results are

On the same base weights, a PEFT-written adapter applied in rustmlx gives PEFT's logits within
2.3e-7 of each row's largest logit. The test tolerance is 1e-5, more than 6000 times below the
smallest adapter effect. `tests/peft_interop.rs` checks this on every `make check` against fixtures
written by PEFT itself (`scripts/peft_reference.py`).

Training curves are not expected to match Unsloth's exactly: different kernels sum in different
orders. Within rustmlx, training is bit-identical on GPU and CPU and across runs.
