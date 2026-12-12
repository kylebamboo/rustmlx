# Mixture-of-experts models

## Loading

Qwen3-MoE and Qwen2-MoE models (including the Qwen3-VL-MoE text decoder) load from a model directory
like any other model, with `LlamaModel::load(dir, Device::Gpu)` or the `generate` example. Experts
must be stored **packed**, as mlx-lm / mlx-vlm checkpoints do (`mlp.switch_mlp.{gate,up,down}_proj`).
Hugging Face's per-expert layout (`mlp.experts.N.*`) is refused with a clear error. GGUF MoE files
(llama.cpp `qwen3moe` and `qwen2moe`) load with `Gguf::open(path, dev)?.load_model()` (below).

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

## GGUF files

Code: `crates/rustmlx/src/gguf/moe.rs`. Sources: llama.cpp `src/llama-arch.cpp` (key names),
`src/llama-model.cpp` (`LLM_ARCH_QWEN3MOE` / `QWEN2MOE`: hyper-parameters and tensor shapes),
`src/models/qwen3moe.cpp`, `qwen2moe.cpp` and `llama-graph.cpp` (`build_moe_ffn`: the routing), and
`convert_hf_to_gguf.py` (`Qwen2MoeModel`, `Qwen3MoeModel`).

| GGUF | rustmlx (mlx-lm names) | shape (row-major) |
|---|---|---|
| `blk.N.ffn_gate_inp.weight` | `mlp.gate` (router) | [E, D], F32 in llama.cpp's files |
| `blk.N.ffn_gate_exps.weight`, `ffn_up_exps` | `mlp.switch_mlp.gate_proj`, `up_proj` | [E, I, D] |
| `blk.N.ffn_down_exps.weight` | `mlp.switch_mlp.down_proj` | [E, D, I] |
| `blk.N.ffn_{gate,up,down}_shexp.weight` | `mlp.shared_expert.*_proj` (Qwen2-MoE) | [SI, D], [SI, D], [D, SI] |
| `blk.N.ffn_gate_inp_shexp.weight` | `mlp.shared_expert_gate` | llama.cpp `{n_embd}`: [D] or [1, D] -> [1, D] |
| `{arch}.expert_count`, `expert_used_count` | E, k | |
| `{arch}.expert_feed_forward_length` | I (absent: `feed_forward_length / k`, llama.cpp's fallback) | |
| `{arch}.expert_weights_norm` | renormalise the top-k weights (absent: true for `qwen3moe`, false for `qwen2moe`) | |
| `{arch}.expert_shared_feed_forward_length` | SI (informational; the tensors decide) | |

Refused: `expert_gating_func` other than softmax (1), `expert_weights_scale` other than 0 or 1,
`expert_group_count` > 1, and MoE keys on a dense architecture. A layer without `ffn_gate_inp` is
dense. Packed expert tensors of any supported type (Q4_K, Q6_K, Q8_0, ..., or F32/F16/BF16) load
as one [E, N, K] weight per projection; block-quantised ones run `gather_gguf_matmul`
(`Array::try_gather_gguf_matmul`): `gguf_matmul` row by row on the selected expert (the quantised
matmul family: f32 weights, 256-element segment chains, left fold, one rounding), with the expert's
rows reached by a row offset `e * N` into the repacked planes (decode: `gather_gguf_qmatvec`,
qmatvec's schedule per (token, slot); prefill: `moe_bucket`, then `gather_gguf_qmatmul` tiles per
(expert, row block)). Its merge step has kill-matrix rows (docs/MUTATION.md).

### Routing: llama.cpp against the pinned definition

llama.cpp's `build_moe_ffn` for `qwen3moe` computes the same function up to rounding and order; our
definition (FP_CONTRACT.md "Mixture of experts") fixes the bits. The differences:

| step | llama.cpp (`qwen3moe`) | rustmlx |
|---|---|---|
| router | `ffn_gate_inp` F32 matmul in f32 | the same `Linear` in the activation dtype (f32 for a quantised embedding, as in llama.cpp's files) |
| probabilities | `ggml_soft_max` in f32 (its own max, exp and sum order) | fixed-tree softmax with the owned exp |
| selection | `ggml_argsort_top_k` (descending; tie order unspecified) | `top_k`: ties to the lower expert index |
| weights | `get_rows`, then **always** renormalised (`norm_w = true` in `qwen3moe.cpp`, whatever the config), sum clamped below at 6.1e-5 | renormalised by `expert_weights_norm`, absent = true for `qwen3moe`; fixed-tree sum, no clamp |
| combine | each expert output times its weight (rounded), summed in **rank** (probability) order | one FMA chain over the slots in **ascending expert id** |

The clamp can only act when the top-k weights sum below 6.1e-5; they sum to at least k/E (>= 1/4096 for
any E we accept), so it never changes a finite row. `qwen2moe` never renormalises in llama.cpp (and
Hugging Face's default is false too), and its shared-expert gate is `silu(x) / x` (our `1 / (1 + exp(-x))`:
the same sigmoid up to rounding, except that llama.cpp's is NaN at x = 0). Agreement on a real file is
measured below.

### Qwen3-30B-A3B (official `Qwen/Qwen3-30B-A3B-GGUF`, Q4_K_M, M3 Ultra)

48 layers, 128 experts, top-8, expert width 768, every layer sparse; experts Q4_K (some
`ffn_down_exps` Q6_K), router F32, embedding Q4_K (so activations are f32, as in llama.cpp).

| | rustmlx | llama.cpp (build 12977, `llama-bench`) |
|---|---|---|
| GPU == CPU logits | bit for bit, 16-token input through all 48 layers (CPU stream 255 s; `tests/gguf_moe/real.rs`) | |
| Greedy ("... Answer in one sentence. /no_think") | "The capital of France is Paris." | |
| Decode | 68.4 tok/s (14.6 ms/token, `bench_decode`, median after a 20-token prompt) | 122.1 tok/s (tg64): rustmlx 0.56x |
| Prefill 512 / 2048 | 627 / 719 tok/s (`bench_prefill`) | 1966 / 1806 tok/s: 0.32x / 0.40x |
| Memory | peak footprint 20.1 GB (`/usr/bin/time -l`): the experts are repacked into aligned planes (a copy of the 17.3 GiB of weights); load 11.5 s (70 s before the repack ran on several threads) | |

Decode GPU time is 13.5 ms of the 14.6 ms per token (1159 dispatches): as for the MLX checkpoint,
the gathered matrix-vector chains are the limit.

**Agreement with llama.cpp on this file** (WikiText-2 test, `-c 512`, 10 chunks, 2550 scored tokens:
`llama-perplexity --kl-divergence-base`, then `eval_ppl --kl-divergence` scoring rustmlx's logits
against it; docs/EVAL.md): mean KLD **0.0019 ± 0.0001**, median 0.0004, 99th percentile 0.024; same
top-1 token **98.0 ± 0.3 %**; RMS Δp 1.29 %; PPL 9.744 (rustmlx) against 9.712 (llama.cpp's base;
9.758 in its own run). For comparison, a dense Qwen3-0.6B Q4_K_M file gives 0.0006 between the
engines (docs/EVAL.md). The likely source of the MoE's extra difference (not yet measured per layer:
llama.cpp's tools do not dump the full selection) is a top-8 selection that flips between engines when
two router probabilities lie within rounding of each other, a discrete change that one rounding
difference can cause.

## Fine-tuning MoE models

LoRA on MoE models adapts **attention only** in v1: `q_proj`, `k_proj`, `v_proj`, `o_proj`. The
router, the packed experts and any shared expert stay frozen, and are not adaptable. Configurations
that target `gate_proj`/`up_proj`/`down_proj` on MoE layers are refused. Gradients flow through the
frozen experts to the adapters, and training is bit-identical on GPU and CPU (`tests/moe_lora.rs`).
Batching and gradient accumulation work as for dense models (see [lora.md](lora.md)).

Not supported yet: adapters on experts, router training (with its load-balancing loss), and GGUF
`qwen35moe` (Qwen3.5-MoE) files.
