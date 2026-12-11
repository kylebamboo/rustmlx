# LoRA / QLoRA fine-tuning

`rustmlx::lora` trains low-rank adapters on a frozen `LlamaModel` (Llama, Qwen2, Qwen3), whatever
the base weights are: dense (f32/f16/bf16), MLX 4/8-bit, or GGUF Q8_0/Q4_K/Q6_K ("QLoRA").
Training is deterministic: the same data, seed and settings give the same losses, gradient norms and
adapter bits on every run, on the GPU or the CPU. The arithmetic is pinned in
[FP_CONTRACT.md](FP_CONTRACT.md) "LoRA".

## Quick start

```
cargo run --release -p rustmlx --example lora_train -- --steps 60 --out my-adapter <model-dir or .gguf>
cargo run --release -p rustmlx --example generate -- --adapter my-adapter <model-dir or .gguf> "<prompt>"
```

`lora_train --data pairs.jsonl` reads one `{"prompt": ..., "response": ...}` object per line. Each
pair is wrapped in the model's chat format, and only the response tokens (plus the end-of-turn token)
are trained on. Other flags: `--rank R`, `--alpha A`, `--mlp` (also adapt gate/up/down), `--rslora`,
`--lr X`, `--seed S`, `--cpu`.

```rust
use rustmlx::lora::{completion_mask, LoraAdapter, LoraConfig, LoraTrainer};
model.adapter = Some(LoraAdapter::new(&model, LoraConfig::default())?); // r 8, alpha 16, q/k/v/o
let mut trainer = LoraTrainer::new(&model, 1e-3, 0.0)?;                  // AdamW, lr, weight decay
let stats = trainer.step(&mut model, &tokens, &completion_mask(prompt_len, tokens.len()))?;
println!("loss {} grad norm {}", stats.loss, stats.grad_norm);
model.adapter.as_ref().unwrap().save("my-adapter")?;                    // PEFT layout
model.adapter = Some(LoraAdapter::load("my-adapter", &model)?);          // or a PEFT/Unsloth adapter
```

A freshly created adapter has B = 0 and leaves the model's logits unchanged bit for bit. Every forward
(`forward`, `generate_*`) applies `model.adapter` when it is set.

## Files (Hugging Face PEFT layout)

- `adapter_model.safetensors`: f32 tensors `base_model.model.model.layers.{i}.self_attn.{q,k,v,o}_proj.lora_A.weight`
  `[r, in]` and `...lora_B.weight` `[out, r]` (and `mlp.{gate,up,down}_proj`), metadata `{"format": "pt"}`.
- `adapter_config.json`: `peft_type: "LORA"`, `r`, `lora_alpha`, `target_modules`, `use_rslora`,
  `rank_pattern`, `alpha_pattern`, `layers_to_transform`, `bias: "none"`, `task_type: "CAUSAL_LM"`, and
  PEFT's other fields at their defaults.

Loading accepts adapters written by PEFT or Unsloth: f32, f16 or bf16 tensors; `target_modules` as leaf
names, full module paths or `"all-linear"`; `rank_pattern`/`alpha_pattern` keys that are module names
(PEFT treats them as regexes; other regex syntax is refused); `layers_to_transform`. These are refused with
`Unsupported`: DoRA, `fan_in_fan_out`, `modules_to_save`, adapters on the embedding or `lm_head`, bias
modes other than `"none"`, and any other non-default PEFT field. Unknown tensors, missing A/B pairs and
shape mismatches are `Format` errors.

## Choosing r and alpha

- Start with r = 8 or 16 on q/k/v/o. Adding the MLP (`--mlp`) gives more capacity for new knowledge or
  style, at about 2x the adapter size.
- If the loss plateaus and memory allows, double r.
- If the model overfits (training loss falls but outputs degrade), or memory is short, halve r or adapt
  only q and v.
- alpha is usually 2r (the default 16 for r = 8): the update is scaled by alpha / r, so keeping alpha / r
  fixed keeps the effective learning rate roughly fixed when you change r.
- For higher ranks (32 and up), use rsLoRA (`use_rslora`, scale alpha / sqrt(r)), which keeps the
  update's scale stable as r grows.
- Per-module ranks: `rank_pattern` (e.g. `{"mlp.down_proj": 4}`) and `alpha_pattern`, as in PEFT.

## Limits (v1)

- One sequence per step (batch 1, any length); no padding or gradient accumulation yet.
- No dropout (PEFT's `lora_dropout` is written as 0 and ignored on load).
- No AdaLoRA, DoRA or dynamic rank. Adapters are never merged into the base weights (a merged
  quantised weight would no longer be the frozen base).
