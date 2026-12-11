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
are trained on. Other flags: `--batch B` (sequences per micro-batch), `--accum N` (micro-batches per
update), `--rank R`, `--alpha A`, `--mlp` (also adapt gate/up/down), `--rslora`, `--lr X`, `--seed S`,
`--cpu`. Pairs are taken in file order, cycling; nothing is sorted or bucketed, so a run is
reproducible from the file alone. Each step prints its tokens, target count, loss, gradient norm, time
and tokens/s.

**GPU is required for real-model training.** The CPU stream (`--cpu`, `Device::Cpu`) is the exact
reference: it gives the same bits as the GPU and is what the tests compare against, on small models.
On a 0.6B model a CPU step takes minutes (a GPU step about a quarter of a second).

```rust
use rustmlx::lora::{completion_mask, LoraAdapter, LoraConfig, LoraTrainer};
model.adapter = Some(LoraAdapter::new(&model, LoraConfig::default())?); // r 8, alpha 16, q/k/v/o
let mut trainer = LoraTrainer::new(&model, 1e-3, 0.0)?;                  // AdamW, lr, weight decay
let stats = trainer.step(&mut model, &tokens, &completion_mask(prompt_len, tokens.len()))?;
println!("loss {} grad norm {}", stats.loss, stats.grad_norm);
model.adapter.as_ref().unwrap().save("my-adapter")?;                    // PEFT layout
model.adapter = Some(LoraAdapter::load("my-adapter", &model)?);          // or a PEFT/Unsloth adapter
```

## Batches and gradient accumulation

```rust
use rustmlx::lora::{Batch, LoraTrainer};
// several (tokens, mask) pairs, right-padded with a valid token id (0 or the tokenizer's pad)
let batch = Batch::new(vec![(tokens_a, mask_a), (tokens_b, mask_b)], pad_id)?;
let stats = trainer.step_batch(&mut model, &batch)?;      // stats.loss, .grad_norm, .targets

// gradient accumulation: one AdamW update over several micro-batches
let stats = trainer.step_accum(&mut model, &[batch1, batch2, batch3])?;
// or incrementally (each micro-batch is evaluated before the next is built):
trainer.accumulate(&model, &batch1)?;
trainer.accumulate(&model, &batch2)?;
let stats = trainer.apply(&mut model)?;                    // or trainer.discard()
```

- **Padding is on the right** and needs no attention mask: with the causal mask no real token ever sees
  a pad, and every op is per row, so each sequence's logits in a batch are bit-identical to running it
  alone (FP_CONTRACT "LoRA", padded batch; the one exception is the sign of an exactly-zero value in FTZ
  corner cases). Pads are never targets. Group sequences of similar length to waste less compute on pads.
- **Loss:** the mean over every target token of the batch (or of all micro-batches of an accumulated
  step), not the mean of per-sequence means. A batch of one sequence is exactly `step`.
- **Accumulation** adds each micro-batch's gradient of its summed NLL in order, then scales once by
  `1 / total targets`; the gradient norm (`StepStats::grad_norm`) is that of the accumulated gradient,
  and AdamW steps once. It equals one big batch in real arithmetic but not bit for bit (different
  rounding); it is still identical on GPU and CPU and across runs. Use it when a big batch does not fit
  in memory: only one micro-batch's activations are live at a time.
- A failed step (e.g. an out-of-range token id) changes neither the adapter nor the optimizer;
  `step_accum` also drops its partial accumulation. While an accumulation is pending, `step` and
  `step_batch` refuse to run.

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

Moving adapters between rustmlx and Unsloth or PEFT is covered in [unsloth.md](unsloth.md). The
underlying PEFT and Unsloth facts, with sources, are in [LORA_INTEROP.md](LORA_INTEROP.md). On MoE
models adapters attach to attention only: see [moe.md](moe.md).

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

- Training computes in f32 (adapters, gradients, optimizer); no reduced-precision compute path.
- No dropout (PEFT's `lora_dropout` is written as 0 and ignored on load).
- No AdaLoRA, DoRA or dynamic rank. Adapters are never merged into the base weights (a merged
  quantised weight would no longer be the frozen base).
