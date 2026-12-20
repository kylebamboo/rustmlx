# Post-training: LoRA, QLoRA, LoRA+, DoRA / QDoRA, IA³, DPO / SimPO / ORPO & full fine-tuning

`rustmlx::lora` and `rustmlx::dpo` train deterministic `f32` adapters on a frozen `LlamaModel`
(Llama, Llama 4, Mistral, Mixtral, Phi-4, DeepSeek-R1-Distill-Qwen, Qwen2/2.5/3, Qwen3.5/3.6/3.8 hybrids,
Qwen2/3/3.5-MoE, Qwen4-35B-A3B, Muse-Glimmer-30B, Gemma 4, and looped Inkling 2; adapters are refused on
gpt-oss, DeepSeek2 / Kimi K2 / GLM-4.7 and GLM-5: `LoraTrainer` / `DpoTrainer` refuse them at construction), whatever the base
weights are: dense (`f32`/`f16`/`bf16`), MLX 4/8-bit, or GGUF (`Q8_0`/`Q4_K`/`Q6_K`/`IQ4_XS`/`IQ3_S`/`IQ3_XXS`/...).
Training is Tier T2 bit-exact (`Device::Gpu == Device::Cpu` 0-ULP;
[FP_CONTRACT.md](FP_CONTRACT.md) "LoRA", [FP_CONTRACT_DORA.md](FP_CONTRACT_DORA.md),
[FP_CONTRACT_DPO.md](FP_CONTRACT_DPO.md)).

## Post-training offerings & execution commands

| Method | Base Weights | How to execute in `rustmlx` |
|---|---|---|
| **Ordinary LoRA** | Dense `bf16`/`f16`/`f32` dir | `rustmlx lora-train --rank 16 --alpha 32 --lr 2e-4 --lr-schedule cosine --warmup-steps 10 --steps 100 --data train.jsonl --out adapter --save-merged merged <bf16-dir>` |
| **QLoRA** | GGUF or MLX 4/8-bit | `rustmlx lora-train --rank 16 --alpha 32 --lr 2e-4 --lr-schedule cosine --warmup-steps 10 --batch 1 --accum 8 --steps 100 --data train.jsonl --out adapter <model.gguf>` |
| **LoRA+** ($\eta_B = R\,\eta_A$) | Dense, MLX 4/8-bit, or GGUF | `rustmlx lora-train --loraplus-lr-ratio 16 --lr 5e-5 --lr-schedule cosine --warmup-steps 10 --rank 16 --alpha 32 --steps 100 --data train.jsonl --out adapter <model>` |
| **DoRA / QDoRA** (`use_dora`) | Dense (`DoRA`) or quantised (`QDoRA`) | `rustmlx lora-train --dora --loraplus-lr-ratio 8 --rank 16 --alpha 32 --lr 2e-4 --steps 100 --data train.jsonl --out dora-adapter <model>` |
| **IA³** (`peft_type = "IA3"`) | Dense, MLX 4/8-bit, or GGUF | `rustmlx lora-train --ia3 --lr 1e-3 --lr-schedule cosine --warmup-steps 10 --steps 100 --data train.jsonl --out ia3-adapter <model>` |
| **DPO** (`--loss dpo`, 1-model $\pi_{\text{ref}}$) | Dense, MLX 4/8-bit, or GGUF | `rustmlx dpo-train --loss dpo --beta 0.1 [--dora] [--loraplus-lr-ratio 8] --lr 5e-5 --steps 100 --data prefs.jsonl --out dpo-adapter [--init-adapter sft-adapter] <model>` |
| **SimPO** (`--loss simpo`, ref-free) | Dense, MLX 4/8-bit, or GGUF | `rustmlx dpo-train --loss simpo --beta 2.0 --gamma 0.5 --lr 5e-5 --steps 100 --data prefs.jsonl --out simpo-adapter <model>` |
| **ORPO** (`--loss orpo`, joint SFT+odds) | Dense, MLX 4/8-bit, or GGUF | `rustmlx dpo-train --loss orpo --lambda 0.1 [--dora] --lr 8e-5 --steps 100 --data prefs.jsonl --out orpo-adapter <model>` |
| **Full-parameter SFT** | Dense `bf16`/`f16`/`f32` dir | `rustmlx full-train --lr 1e-5 --lr-schedule cosine --warmup-steps 5 --weight-decay 0.01 --freeze-embed --batch 1 --accum 8 --steps 50 --data train.jsonl --out ft-dir <bf16-dir>` |
| **Adapter merge** (`LoRA`/`DoRA`/`IA³`) | Any adapter -> dense `bf16`/`f16`/`f32` dir | `rustmlx lora-merge --base <bf16-dir> --adapter <adapter-dir> --out <merged-dir> [--dtype bf16]` |
| **`imatrix` + GGUF export** | Dense dir or float `.gguf` | `rustmlx imatrix -f calib.txt -o imatrix.gguf <merged-dir> && rustmlx quantize --type q4_k_m --imatrix imatrix.gguf --input <merged-dir> --output model-q4_k_m.gguf` |
| **Procrustes steering** | Dense, MLX 4/8-bit, or GGUF | `rustmlx steer --mode cross-model --donor <big> --recip <small> --donor-layer 32 --recip-layer 28 --calib prompts.txt --save-map map.safetensors` |

*(Note: `"peft_type": "PREFIX_TUNING"` is refused fail-closed with `Error::Unsupported` because virtual past-KV prefixes are incompatible with recurrent `GatedDeltaNet` states, Qwen4 QSA/PLE caches, and looped Inkling 2 KV slots.)*

## Quick start

```
rustmlx lora-train --steps 60 --out my-adapter <model-dir or .gguf>
rustmlx generate --adapter my-adapter <model-dir or .gguf> "<prompt>"
# On a dense bf16/f16/f32 safetensors model, optionally merge into a standalone HF checkpoint:
rustmlx lora-merge --base <model-dir> --adapter my-adapter --out my-merged-model
```

`lora_train --data pairs.jsonl` reads one `{"prompt": ..., "response": ...}` object per line. Each
pair is wrapped in one of 7 chat formats detected from the tokenizer's special tokens
(`dpo::chat::ChatDelimiters`: ChatML, DeepSeek-R1-Distill
`<｜begin▁of▁sentence｜><｜User｜>...<｜Assistant｜><think>\n...<｜end▁of▁sentence｜>`, Llama 3, Llama 4,
Muse, Gemma 4, Inkling 2; other vocabularies are refused), and only the response tokens (plus the
end-of-turn token) are trained on. By default `lora_train` adapts **attention and FFN** (`all-linear`) on dense and
hybrid models, and **attention only** on MoE models (opt in to MoE experts via `--targets attn+experts`,
`--targets experts`, or `--targets all-linear`; pass `--peft-experts` to save 2-D `mlp.experts.{0..E}.*`
PEFT/Unsloth keys instead of packed 3-D `switch_mlp.*`).
Flags (full table: [CLI_REFERENCE.md](CLI_REFERENCE.md) §2.2, or `rustmlx lora-train --help`):
`--targets SPEC` (`all-linear`, `attn`, `mlp`, `attn+mlp`, `experts`,
`attn+experts`, `shared-expert`, `attn+shared-expert`, `linear-attn`, or comma-separated names like
`q_proj,v_proj,gate_proj,up_proj,down_proj`),
`--dora` (DoRA / QDoRA), `--ia3` (IA³ vectors; with `--feedforward-modules LIST`; the rank, alpha,
rsLoRA, dropout, seed, pattern and LoRA+ flags are refused with it, and `--feedforward-modules`
without it),
`--lr X`, `--lr-schedule constant|cosine|linear`, `--warmup-steps W`, `--min-lr M`,
`--loraplus-lr-ratio R` (LoRA+: `lora_B` learns `R` times faster),
`--rank R`, `--alpha A`, `--dropout P` (bit-exact Philox-4x32-10 training dropout,
[FP_CONTRACT_LORA_DROPOUT.md](FP_CONTRACT_LORA_DROPOUT.md)), `--rank-pattern K:R,...`,
`--alpha-pattern K:A,...`, `--layers SPEC` (e.g. `0,1` or `12..28`), `--train-norms`,
`--train-lm-head`, `--modules-to-save LIST` (train decoder RMSNorms and/or untied dense `lm_head`
full-rank with f32 master weights, [FP_CONTRACT_MODULES_TO_SAVE.md](FP_CONTRACT_MODULES_TO_SAVE.md)),
`--peft-experts` (write 2-D `mlp.experts.{0..E}.*` keys on MoE expert adapters),
`--save-merged DIR` and `--merged-dtype bf16|f16|f32` (merge and export a standalone Hugging Face
safetensors checkpoint after training on a dense base, [FP_CONTRACT_LORA_MERGE.md](FP_CONTRACT_LORA_MERGE.md)),
`--batch B`, `--accum N`,
`--rslora`, `--seed S`, `--low-mem` (caps the idle Metal buffer pool at 256 MiB), `--cpu` (legacy `--mlp` / `--linear-attn` flags select `q/k/v/o`
plus those projections and are mutually exclusive with `--targets`). Pairs
are taken in file order, cycling; nothing is sorted or bucketed, so a run is reproducible from the
file alone. Each step prints its tokens, target count, loss, gradient norm, time and tokens/s.

**GPU is required for real-model training.** The CPU stream (`--cpu`, `Device::Cpu`) is the exact
reference: it gives the same bits as the GPU and is what the tests compare against, on small models.
On a 0.6B model a CPU step takes minutes (a GPU step about a quarter of a second).

```rust
use rustmlx::lora::{completion_mask, LoraAdapter, LoraConfig, LoraTrainer};
// for_model: r 8, alpha 16, all-linear on dense/hybrid, attention-only on MoE (lora-train's
// default targets); LoraConfig::default() targets q/k/v/o only
let cfg = LoraConfig { r: 16, alpha: 32.0, ..LoraConfig::for_model(&model.config) };
model.adapter = Some(LoraAdapter::new(&model, cfg)?);
let mut trainer = LoraTrainer::new(&model, 1e-3, 0.0)?;                  // AdamW, lr, weight decay
let stats = trainer.step(&mut model, &tokens, &completion_mask(prompt_len, tokens.len()))?;
println!("loss {} grad norm {}", stats.loss, stats.grad_norm);
model.adapter.as_ref().unwrap().save("my-adapter")?;                    // PEFT layout
LoraAdapter::load_into("my-adapter", &mut model)?;                      // loads LoRA + modules_to_save
```

### Training norms and `lm_head` (`modules_to_save`)

Add `with_norms()`, `with_all_norms(&model)` (includes `q_norm`/`k_norm` when present), or
`with_lm_head()` to `LoraConfig` (or pass `--train-norms` / `--train-lm-head` /
`--modules-to-save norms,lm_head` to `lora_train`) to train decoder RMSNorms and/or an untied dense
`lm_head` full-rank with f32 master weights alongside LoRA adapters
([FP_CONTRACT_MODULES_TO_SAVE.md](FP_CONTRACT_MODULES_TO_SAVE.md)).
`LoraAdapter::load_into(dir, &mut model)` (used automatically by `generate --adapter`) restores any
previously attached `modules_to_save` base weights and installs the new saved weights; use
`LoraAdapter::detach_from(&mut model)` to detach and restore the base model cleanly. Plain
`LoraAdapter::load(dir, &model)` refuses adapters with `modules_to_save`. `embed_tokens`, tied or
quantised `lm_head`, and norms on Qwen3.5 / Qwen3.5-MoE hybrids, Qwen4, Muse-Glimmer and Gemma 4
are refused (`Unsupported`), so `--train-norms` fails on those models.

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
  `[r, in]` and `...lora_B.weight` `[out, r]` (and `mlp.{gate,up,down}_proj`), plus PEFT 0.22.0
  `modules_to_save` weights (`base_model.model.model.layers.{i}.input_layernorm.weight`,
  `...post_attention_layernorm.weight`, `...self_attn.{q,k}_norm.weight`,
  `base_model.model.model.norm.weight`, `base_model.model.lm_head.weight`), metadata `{"format": "pt"}`.
- `adapter_config.json`: `peft_type: "LORA"`, `r`, `lora_alpha`, `lora_dropout`, `target_modules`, `use_rslora`,
  `rank_pattern`, `alpha_pattern`, `layers_to_transform`, `modules_to_save`, `bias: "none"`, `task_type: "CAUSAL_LM"`, and
  PEFT's other fields at their defaults.

Loading accepts adapters written by PEFT or Unsloth: f32, f16 or bf16 tensors; `"peft_type": "LORA"`
(including `"use_dora": true` DoRA `.lora_magnitude_vector` / `.lora_magnitude_vector.weight`) and
`"peft_type": "IA3"` (`.ia3_l` / `.ia3_l.weight`); `target_modules` as leaf names, full module paths
or `"all-linear"`; `rank_pattern`/`alpha_pattern` keys that are module names (other regex syntax is
refused); `layers_to_transform`; and supported `modules_to_save` via `LoraAdapter::load_into`. These
are refused fail-closed with `Unsupported`: `"PREFIX_TUNING"`, `fan_in_fan_out`, PiSSA/OLoRA/CorDA/LoftQ
`init_lora_weights`, unsupported `modules_to_save` (`embed_tokens`, tied/quantised `lm_head`,
zero-centred norms), adapters on the embedding or `lm_head`, and bias modes other than `"none"`.

Moving adapters between rustmlx and Unsloth or PEFT is covered in [unsloth.md](unsloth.md). The
underlying PEFT and Unsloth facts, with sources, are in [LORA_INTEROP.md](LORA_INTEROP.md). On MoE
models adapters attach to attention and packed experts (`mlp.switch_mlp.{gate,up,down}_proj`,
[FP_CONTRACT_MOE_LORA.md](FP_CONTRACT_MOE_LORA.md)): see [moe.md](moe.md).

## Hybrid models (Qwen3.5)

On Qwen3.5 (Gated DeltaNet linear-attention layers mixed with gated full-attention layers) every
projection of the text decoder can carry an adapter. Training is bit-exact in the same way (the
recurrence's gradient is pinned in
[FP_CONTRACT_LINEAR_ATTENTION_GRAD.md](FP_CONTRACT_LINEAR_ATTENTION_GRAD.md)).

| Layer | Modules (PEFT names) |
|---|---|
| linear attention | `linear_attn.in_proj_qkv`, `in_proj_z`, `in_proj_b`, `in_proj_a`, `out_proj`; `mlp.gate_proj`, `up_proj`, `down_proj` |
| full attention | `self_attn.q_proj` (query and output gate rows together), `k_proj`, `v_proj`, `o_proj`; the MLP |

- `LoraConfig::with_linear_attn()` (`lora_train --linear-attn`) adds the five linear-attention names.
  `"all-linear"` adapts every module above. A leaf name applies to the layers that have it: `q_proj`
  adapts only the full-attention layers.
- **Names.** Published Qwen3.5 checkpoints (`Qwen3_5ForConditionalGeneration`) keep the decoder under
  `model.language_model.`. Adapters are saved with PEFT's names for that model, also when the weights came
  from an MLX conversion or a GGUF file
  (`base_model.model.model.language_model.layers.{i}.linear_attn.in_proj_qkv.lora_A.weight`). A text-only
  `Qwen3_5ForCausalLM` config (root `model_type` `qwen3_5_text`) saves `model.layers.{i}...`. Both forms load.
  The same holds for every `*ForConditionalGeneration` model (e.g. Qwen3-VL, whose `config.json` nests a
  `text_config`): its adapters use `model.language_model.layers.`.
- **Refused** (`Unsupported`): `conv1d`, the vision tower and the MTP head (not loaded by rustmlx), a
  full path naming a module its layer does not have, and regex `target_modules` strings. Unsloth's
  vision-model path (`FastVisionModel.get_peft_model`) saves a regex, so convert it to a list of names
  first.
- **Memory.** The backward pass does not store the recurrent states. It keeps one checkpoint state per
  chunk of tokens and recomputes the chunk (32 tokens on Qwen3.5-0.8B; a static rule that never
  changes bits).
- **LoRA with residual steering** is allowed on hybrids, as on dense models: nothing refuses the
  combination. Both the forward (`LlamaModel` in `nn/model.rs`) and the tapped forward
  (`steer/tap.rs`) apply the steering hook to each block's output after its LoRA-adapted
  linear-attention or attention projections and MLP, so steering sees the post-LoRA residual
  ([FP_CONTRACT_STEER.md](FP_CONTRACT_STEER.md)). The test `lora_and_steering_coexist_post_lora`
  checks this on a dense model only; the hybrid steering tests run without an adapter. From the CLI,
  `rustmlx serve --lora DIR --control-vector FILE` (single model) combines them; `rustmlx generate`
  has no steering flag and `rustmlx steer` no adapter flag. Steering itself is refused on Qwen4,
  Inkling 2 and GLM-5, and LoRA on gpt-oss, DeepSeek2/GLM-4.7 and GLM-5, whatever the other one is.
  Training refuses a model with steering attached: `LoraTrainer` and `DpoTrainer` (`lora-train`,
  `dpo-train`; at construction and at every step), `full-train` and `rustmlx imatrix`.

## Dense Qwen2.5 & DeepSeek-R1-Distill-Qwen models

`DeepSeek-R1-Distill-Qwen-7B`, `DeepSeek-R1-Distill-Qwen-14B`, and base Qwen2.5 dense checkpoints
(`Qwen2ForCausalLM`, `model_type: "qwen2"`, q/k/v biases, no q/k norms, untied `lm_head`) load
directly onto `LlamaModel` with no safetensors key renames and use the existing `rustmlx::lora`
path: frozen bf16 dense base weights (or existing MLX 4-bit affine / GGUF Q8_0, Q4_K, Q6_K QLoRA
weights) with f32 adapters (`base_model.model.model.layers.{i}...`). Both `generate` and
`lora_train` wrap prompts identically with `<｜begin▁of▁sentence｜><｜User｜>{prompt}<｜Assistant｜><think>\n`
(and terminate/stop on `<｜end▁of▁sentence｜>`), so adapters train on the exact prefix `generate`
feeds. Note that official DeepSeek-R1-Distill `tokenizer.json` has a `ByteLevel` post-processor
(no `TemplateProcessing`), whereas `tokenizer_config.json` sets `add_bos_token: true`: chat-wrapped
prompts write `<｜begin▁of▁sentence｜>` explicitly, while `--raw --add-special` adds BOS on a GGUF
file (`tokenizer.ggml.add_bos_token = true`) but not on `tokenizer.json`.

## Choosing r and alpha

- Start with r = 8 or 16 on all linear layers (the `lora_train` default: attention + FFN). If
  memory is short or the model overfits, narrow targets (e.g. `--targets attn` or `--targets q_proj,v_proj`)
  or add `--dropout 0.05`.
- If the loss plateaus and memory allows, double r.
- If the model overfits (training loss falls but outputs degrade), or memory is short, halve r or adapt
  only q and v.
- alpha is usually 2r (the default 16 for r = 8): the update is scaled by alpha / r, so keeping alpha / r
  fixed keeps the effective learning rate roughly fixed when you change r.
- For higher ranks (32 and up), use rsLoRA (`use_rslora`, scale alpha / sqrt(r)), which keeps the
  update's scale stable as r grows.
- Per-module ranks: `rank_pattern` (e.g. `{"mlp.down_proj": 4}`) and `alpha_pattern`, as in PEFT.

## Ordinary LoRA (`bf16`/`f16`/`f32` safetensors) vs QLoRA, and merging adapters

`rustmlx::lora` uses the same deterministic `f32` low-rank training engine across both modes
(`lora_train` logs which mode is active at startup via `LlamaModel::is_dense_float()` and
`lora::estimate_memory`):

- **Ordinary LoRA** (non-quantised `bf16`/`f16`/`f32` safetensors directory, including dense MoE in
  either standard Hugging Face `mlp.experts.{0..E}.*` or `mlx-lm` `mlp.switch_mlp.*` layout):
  trains directly against the exact published floating-point weights with zero quantisation noise,
  simplifies parity checks against Hugging Face `transformers` + `peft` / Unsloth `bf16` LoRA, and
  supports **deterministic adapter merging (`merge_and_unload`)** into a standalone Hugging Face
  safetensors checkpoint (or subsequent `quantize` to GGUF).
- **QLoRA** (MLX affine 4/8-bit safetensors or GGUF `Q8_0`/`Q4_K`/`Q6_K`/`IQ4_XS`/...): keeps base
  weights compressed (roughly `3x–4x` smaller resident base footprint) and computes backward passes
  directly over packed blocks ([FP_CONTRACT_QMATMUL_T.md](FP_CONTRACT_QMATMUL_T.md)). QLoRA adapters
  run via `--adapter` (merging into a quantised base is refused fail-closed, because re-quantising
  would alter frozen blocks; to merge a QLoRA adapter, load the matching `bf16` Hugging Face base
  checkpoint and run `lora_merge`).

To merge an adapter into a dense base model ([FP_CONTRACT_LORA_MERGE.md](FP_CONTRACT_LORA_MERGE.md)):

```sh
# Standalone merge + export (preserves base dtype by default, or convert with --dtype bf16|f16|f32):
cargo run --release -p rustmlx --example lora_merge -- \
  --base path/to/bf16-model --adapter my-adapter --out merged-model --dtype bf16

# Or merge directly at the end of lora_train:
cargo run --release -p rustmlx --example lora_train -- \
  --steps 50 --out my-adapter --save-merged merged-model path/to/bf16-model
```

```rust
use rustmlx::{Dtype, lora::{LoraAdapter, save_merged_checkpoint}};
// In-memory merge_and_unload (clears model.adapter = None):
LoraAdapter::merge_attached(&mut model, None)?;
// Or merge an adapter and atomically export a standalone HF safetensors directory:
save_merged_checkpoint(&mut model, &adapter, base_dir, "merged-model", Some(Dtype::BF16))?;
```

## Full dense fine-tuning (`rustmlx::finetune`)

For dense checkpoints (`F32`, `BF16`, or `F16`; Llama, Qwen2/Qwen2.5, DeepSeek-R1-Distill-Qwen,
Qwen3, and dense hybrid Qwen3.5; Mistral (sliding window included) and Phi-4 pass the same checks but
are untested; MoE, quantised, Qwen4, Llama 4, Inkling 2, Muse-Glimmer and Gemma 4 models are
refused), `rustmlx::finetune::FullTrainer` and `rustmlx full-train` train
every parameter full-rank with f32 master weights and export a Hugging Face safetensors checkpoint
(single-file or 4 GiB sharded) that loads directly into `generate`
([FP_CONTRACT_FULL_FINETUNE.md](FP_CONTRACT_FULL_FINETUNE.md)):

```
rustmlx full-train --steps 20 --lr 1e-5 --out my-model <model-dir>
rustmlx generate my-model "<prompt>"
```

## Limits (v1)

- Training computes in f32 (adapters, master weights, gradients, optimizer); QLoRA backward reads packed MLX affine and GGUF weights directly ([FP_CONTRACT_QMATMUL_T.md](FP_CONTRACT_QMATMUL_T.md)) without materialising dequantised weights.
- Dropout (`lora_dropout`) is bit-exact during training ([FP_CONTRACT_LORA_DROPOUT.md](FP_CONTRACT_LORA_DROPOUT.md)) and never applied at inference.
- **Supported post-training surface:** LoRA, QLoRA, LoRA+ (`--loraplus-lr-ratio`), DoRA & QDoRA
  (`--dora`, row-chunked `||W + s BA||_2` with zero persistent dequant cache), IA³ (`--ia3`),
  preference optimization (`rustmlx dpo-train`: `DPO` with zero-extra-RAM `DetachedRefGuard`,
  `SimPO`, and `ORPO`), MoE `attn` / `shared-expert` / `experts` (`3-D switch_mlp` & `2-D PEFT`),
  Philox dropout, `modules_to_save` (`RMSNorm` + untied dense `lm_head`), deterministic dense
  `lora-merge` (`LoRA`, `DoRA`, and `IA³`), and `rustmlx full-train`. Merging into quantised
  (MLX affine or GGUF) base weights is refused fail-closed; merge against the dense
  `bf16`/`f16`/`f32` safetensors base instead.
