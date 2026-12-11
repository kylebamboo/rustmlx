# Mixture-of-experts models

## Loading

Qwen3-MoE and Qwen2-MoE models (including the Qwen3-VL-MoE text decoder) load from a model directory
like any other model, with `LlamaModel::load(dir, Device::Gpu)` or the `generate` example. Experts
must be stored **packed**, as mlx-lm / mlx-vlm checkpoints do (`mlp.switch_mlp.{gate,up,down}_proj`).
Hugging Face's per-expert layout (`mlp.experts.N.*`) is refused with a clear error. GGUF MoE files
are not supported yet.

Routing follows Hugging Face's definition. The router softmax is computed in f32, top-k ties go to
the lower expert index, the selected weights are renormalised when the config says so, and the
expert outputs are combined in ascending expert id. The result is identical on GPU and CPU; the exact
rules are in [FP_CONTRACT.md](FP_CONTRACT.md) "Mixture of experts". A model with a shared expert
(Qwen2-MoE) adds it once, after the routed experts.

## Speed and memory (M3 Ultra, Qwen3-VL-30B-A3B 4-bit)

| | |
|---|---|
| Load | about 33 s, 18.2 GB resident (the MLX files need one aligned copy) |
| Decode | about 41 tok/s |
| Prefill | about 665 tok/s at 512 tokens, 740 tok/s at 2k |
| Prefill peak | about 19.9 GB |

Machines with 32 GB or less won't hold this model. The buffer-pool cap (see
[inference.md](inference.md)) does not thrash on MoE: timings are the same at 3, 4 and 16 GiB.

## Fine-tuning MoE models

LoRA on MoE models adapts **attention only** in v1: `q_proj`, `k_proj`, `v_proj`, `o_proj`. The
router, the packed experts and any shared expert stay frozen, and are not adaptable. Configurations
that target `gate_proj`/`up_proj`/`down_proj` on MoE layers are refused. Gradients flow through the
frozen experts to the adapters, and training is bit-identical on GPU and CPU (`tests/moe_lora.rs`).
Batching and gradient accumulation work as for dense models (see [lora.md](lora.md)).

Not supported yet: adapters on experts, router training (with its load-balancing loss), and GGUF MoE
files.
