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
2. Run: `generate --adapter my-adapter <model> "<prompt>"`, or in code
   `model.adapter = Some(rustmlx::lora::LoraAdapter::load("my-adapter", &model)?)`.

What loads:
- plain LoRA, rsLoRA, `rank_pattern` / `alpha_pattern`;
- `layers_to_transform`, which Unsloth often sets;
- `target_modules` as leaf names, full paths, or `"all-linear"`.

What is refused, with a clear error rather than wrong output:
- DoRA;
- `modules_to_save`, i.e. trained full embedding or head copies, which Unsloth writes when you train
  `embed_tokens`/`lm_head`;
- `fan_in_fan_out`;
- adapters whose initialisation needs a modified base (PiSSA, OLoRA, CorDA, LoftQ);
- adapters on MoE experts.

## A rustmlx adapter in Unsloth or PEFT

`lora_train` (or `LoraAdapter::save`) writes exactly PEFT's layout and `adapter_config.json` fields,
including `base_model_name_or_path`. Load it with `PeftModel.from_pretrained(base, "my-adapter")`, or
with Unsloth's loader on the same base model.

## How close the results are

On the same base weights, a PEFT-written adapter applied in rustmlx gives PEFT's logits within
2.3e-7 of each row's largest logit. The test tolerance is 1e-5, more than 6000 times below the
smallest adapter effect. `tests/peft_interop.rs` checks this on every `make check` against fixtures
written by PEFT itself (`scripts/peft_reference.py`).

Training curves are not expected to match Unsloth's exactly: different kernels sum in different
orders. Within rustmlx, training is bit-identical on GPU and CPU and across runs.
