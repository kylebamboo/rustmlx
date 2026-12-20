# Mixture-of-experts models

## Loading

Qwen3-MoE, Qwen2-MoE (including the Qwen3-VL-MoE text decoder), Qwen3.5-MoE (`qwen3_5_moe`, a hybrid:
[LINEAR_ATTENTION.md](LINEAR_ATTENTION.md)), and Mixtral (`MixtralForCausalLM`) models load from a model directory like any other model, with `LlamaModel::load(dir, Device::Gpu)`
or `rustmlx generate`. Experts may be stored:
- **packed** (`mlx-lm` / `mlx-vlm` `mlp.switch_mlp.{gate,up,down}_proj` or `block_sparse_moe.switch_mlp.*`, dense or MLX 4/8-bit),
- in standard **Hugging Face per-expert 2-D layout** (`mlp.experts.{0..E}.{gate,up,down}_proj` or Mixtral `block_sparse_moe.experts.{0..E}.w{1,3,2}`, dense `bf16`/`f16`/`f32` or MLX 4/8-bit, stacked once in ascending expert order; [FP_CONTRACT_LORA_MERGE.md](FP_CONTRACT_LORA_MERGE.md) §4.1, [FP_CONTRACT_MIXTRAL_PHI4.md](FP_CONTRACT_MIXTRAL_PHI4.md)), or
- in **`transformers` v5 fused 3-D layout** (`experts.gate_up_proj` `[E, 2 * I, D]` + `experts.down_proj` `[E, D, I]`), on any of these model types (`SparseMoe::load`; Mixtral under `block_sparse_moe.experts.*`). Float tensors only: MLX-quantised fused experts are refused.

Mixtral configs with an active sliding window (`sliding_window` set and smaller than
`max_position_embeddings`, Mixtral-8x7B v0.1) load and window every layer
([FP_CONTRACT_MIXTRAL_PHI4.md](FP_CONTRACT_MIXTRAL_PHI4.md) §1.1); the published Mixtral 8x7B Instruct /
8x22B configs set `sliding_window` to null and run full attention.

GGUF MoE files (llama.cpp `llama` Mixtral, `qwen3moe`, `qwen2moe`, `qwen35moe`, `qwen4exp`, `gemma4`,
`inkling2` / `inkling2_loop`, `llama4`, `deepseek2` / `kimi_k2` / `mistral4` / `glm4_moe_lite` / `glm_moe_dsa`, and
`gpt-oss`, single-file or multi-shard) load with `Gguf::open(path, dev)?.load_model()` (below). The
routing described here is the softmax routing of the Qwen MoE and Mixtral families; the others route
differently (see "GGUF files").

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
| `blk.N.ffn_gate_exps.weight`, `ffn_up_exps` *(or legacy split `ffn_{gate,up}.{0..E}.weight`)* | `mlp.switch_mlp.gate_proj`, `up_proj` | [E, I, D] |
| `blk.N.ffn_down_exps.weight` *(or legacy split `ffn_down.{0..E}.weight`)* | `mlp.switch_mlp.down_proj` | [E, D, I] |
| `blk.N.ffn_{gate,up,down}_shexp.weight` | `mlp.shared_expert.*_proj` (Qwen2-MoE) | [SI, D], [SI, D], [D, SI] |
| `blk.N.ffn_gate_inp_shexp.weight` | `mlp.shared_expert_gate` | llama.cpp `{n_embd}`: [D] or [1, D] -> [1, D] |
| `{arch}.expert_count`, `expert_used_count` | E, k | |
| `{arch}.expert_feed_forward_length` | I (absent: `feed_forward_length` directly on `llama` Mixtral, or `feed_forward_length / k` on `qwen*moe`, matching llama.cpp) | |
| `{arch}.expert_weights_norm` | renormalise the top-k weights (absent: true for `llama` Mixtral and `qwen3moe`, false for `qwen2moe`) | |
| `{arch}.expert_shared_feed_forward_length` | SI (informational; the tensors decide) | |

The routing keys are checked per architecture (`Gguf::moe_config`, `crates/rustmlx/src/gguf/moe.rs`):

| architecture | `expert_gating_func` | `expert_weights_scale` | `expert_group_count` > 1 |
|---|---|---|---|
| `llama` (Mixtral), `qwen2moe`, `qwen3moe`, `qwen35moe`, `qwen4exp` | softmax (1) or absent | 0, 1 or absent | refused |
| `llama4` | sigmoid (2) or absent: sigmoid pre-input routing ([FP_CONTRACT_LLAMA4.md](FP_CONTRACT_LLAMA4.md) §2) | 0, 1 or absent | refused |
| `inkling2` / `inkling2_loop` | sigmoid (2): biased sigmoid top-k ([FP_CONTRACT_INKLING2.md](FP_CONTRACT_INKLING2.md) §5) | any: the `route_scale` | refused |
| `deepseek2`, `kimi_k2`, `glm4_moe_lite`, `glm_moe_dsa`, `glm5next` | sigmoid (2): DeepSeek-V3 sigmoid grouped top-k with `exp_probs_b` | > 0: `routed_scaling_factor` | grouped selection (`expert_group_used_count`) |
| `kimi-linear` (Kimi-Linear 48B-A3B) | sigmoid (2) only; softmax is refused and an absent key is refused (the reference requires it): the `deepseek2` sigmoid top-k with `exp_probs_b`, one group; the selected weights are always renormalised (the converter writes no `expert_weights_norm`; an explicit `false` is refused) | > 0: `routed_scaling_factor` (2.446) | `expert_group_count` 1 or absent |
| `mistral4` (Mistral Small 4) | softmax (1) or absent; `expert_weights_norm`, shared expert, no `exp_probs_b`; experts in one fused `ffn_gate_up_exps` `[E, 2I, D]` (gate rows, then up rows) or split gate/up | 0, 1 or absent | grouped selection, as `deepseek2` (the checkpoint uses 1) |
| `gpt-oss` | softmax over the selected logits (3) | 0, 1 or absent | refused |

Mistral Small 4 (`mistral4`, 119B total / 6B active) is the `deepseek2` MLA graph with this softmax
routing: 36 layers, 128 routed experts (4 used, `expert_weights_norm`) plus one shared expert, no
dense layers and no router bias. Its experts are one fused `ffn_gate_up_exps` tensor per layer (split
at load into gate and up by whole rows, so any supported quantised type splits exactly) or the split
pair. The Llama-4 query temperature `1 + beta * ln(floor(pos / L) + 1)` scales the whole MLA query:
`attention.temperature_scale` / `attention.temperature_length` when the file has them (any `deepseek2`-family
file that carries them gets the query scale, as the reference's graph does for mistral-large), else, on
`mistral4` with YaRN, beta 0.1 and `L = rope.scaling.original_context_length` (8192; a `mistral4` file without `rope.scaling.original_context_length` means 8192 for YaRN too). The YaRN
attention scale of every `deepseek2`-family file is `(attn_factor * (1 + yarn_log_multiplier * ln(factor)))^2 /
sqrt(d_k)` with the file's `yarn_log_multiplier` (default 0.1; the converter writes 0.1 x `mscale_all_dim`). The reference
converter does not write those keys although the Hugging Face model applies the scale, so such a
file differs from the reference's own output only at positions >= 8192. Its SwiGLU outputs exceed the half range
(65504) on some real tokens, which the T1 tile kernels stage the down projection's input in, so under
`ExecMode::Fast` that projection runs on the f32 `Exact` schedule (`DeepSeek2Config::exact_moe_down`; the
reference stages it in bf16 for the same reason). Checked on bartowski's Q4_K_M (119B, 72.6 GB) against the
reference's own logits, 4 chunks x 512 tokens of this repository's docs: PPL 9.88 vs 9.92, mean KLD 0.0114,
same top token 96.3%; the vocabulary's
`tokenizer.ggml.pre` is `pixtral`, read as Tekken (marks join letters, no contractions, BOS added).

Any other value is refused, and so are MoE keys on a dense architecture (`gemma4` reads its own
routing keys: [FP_CONTRACT_GEMMA4.md](FP_CONTRACT_GEMMA4.md) §3.2). The `deepseek2` family and
`gpt-oss` have no companion contract yet; their routing is in `crates/rustmlx/src/moe.rs`
(`V3RoutingConfig`) and `crates/rustmlx/src/gpt_oss.rs`. A layer without `ffn_gate_inp` is
dense. Packed expert tensors of any supported type (Q4_K, Q6_K, Q8_0, ..., or F32/F16/BF16) load
as one [E, N, K] weight per projection; block-quantised ones run `gather_gguf_matmul`
(`Array::try_gather_gguf_matmul`): `gguf_matmul` row by row on the selected expert (the quantised
matmul family: f32 weights, 256-element segment chains, left fold, one rounding), with the expert's
rows reached by a row offset `e * N` into the repacked planes (decode: `gather_gguf_qmatvec`,
qmatvec's schedule per (token, slot); prefill: `moe_bucket`, then `gather_gguf_qmatmul` tiles per
(expert, row block)). Its merge step has kill-matrix rows (docs/MUTATION.md). In decode, gate and
up run as one node, `gather_gguf_qmatvec_swiglu` (both experts' rows over one staged x, then SwiGLU on
the stored values), and the routing after the router as two (`RouteTopK`, `RouteWeights`): 19 dispatches
per MoE layer and token instead of 24, same bits (FP_CONTRACT.md "Mixture of experts", fused nodes).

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
| GPU == CPU logits | bit for bit, 16-token input through all 48 layers (CPU stream about 210 s; `tests/gguf_moe/real.rs`) | |
| Greedy ("... Answer in one sentence. /no_think") | "The capital of France is Paris." | |
| Decode | 72-74 tok/s (13.6-13.9 ms/token, `bench_decode`, median after a 20-token prompt; 68.8 before the fused nodes) | 127.8 tok/s (tg64): rustmlx 0.57x |
| Prefill 512 / 2048 | 674-680 / 805-816 tok/s (`bench_prefill`; 620 / 678-728 before) | 1968 / 1805 tok/s: 0.34x / 0.45x |
| Memory | peak footprint 20.1 GB, maximum resident set 38.1 GB (`/usr/bin/time -l`, decode; measured before the file pages were released after the repack, 2026-12-18): see "Memory" below; load 11.5 s (historical: measured before 6399402, see below) | |

Measured 2026-12 with nothing else large running, alternating the two builds twice (same logits
hashes). Decode: 919 dispatches per token (1159 before), GPU 12.5-12.9 ms of 13.6-13.9. Per MoE layer,
per-node profile (each node in its own command buffer, about 3-4 us of overhead each): router 35.8 ->
27.9 us (`matvec1n`), routing 36 -> 26 us (5 nodes -> `RouteTopK` + `RouteWeights`), gate + up + SwiGLU
65 -> 49 us (one node), down 35 us; attention projections and attention are about half of the step.
Prefill 512: the gathered matmuls are 69 % of GPU time (603 -> 533 ms; the old bucketing alone was
103 ms); prefill 2048: attention is 12 %.

**Agreement with llama.cpp on this file** (WikiText-2 test, `-c 512`, 10 chunks, 2550 scored tokens:
`llama-perplexity --kl-divergence-base`, then `eval_ppl --kl-divergence` scoring rustmlx's logits
against it; docs/EVAL.md): mean KLD **0.0019 ± 0.0001**, median 0.0004, 99th percentile 0.024; same
top-1 token **98.0 ± 0.3 %**; RMS Δp 1.29 %; PPL 9.744 (rustmlx) against 9.712 (llama.cpp's base;
9.758 in its own run). For comparison, a dense Qwen3-0.6B Q4_K_M file gives 0.0006 between the
engines (docs/EVAL.md).

### Memory: what the repack costs

Every block-quantised tensor (dense and experts) is repacked into aligned planes of almost the
same size (Q4_K and Q8_0: equal; Q6_K: 212 bytes per 210-byte block), and the file stays mapped
private and copy-on-write. Measured with `/usr/bin/time -l` (the GPU == CPU test): **peak footprint
21.3 GB, maximum resident set 38.5 GB**. The difference, about 17 GB, is the file's pages that the
repack read: clean and file-backed, so in the resident set but not in the footprint, and the OS
drops them under pressure. So the repack does not double the memory that cannot be reclaimed; it
doubles the resident set until the page cache is trimmed.

| option | footprint | resident set | cost and risk |
|---|---|---|---|
| now: repack into new storage | ~21 GB | ~38 GB until the file pages are dropped | load 11.5 s (historical) |
| repack in place in the private mapping | unchanged (the written pages become anonymous copy-on-write pages) | ~21 GB | Q6_K's planes are 1 % larger than its blocks, so it needs another layout or a copy; no other view of the file may overlap a rewritten tensor; load time unchanged |
| repack, then release the read range (**implemented**, below) | unchanged | the repacked copy only | one remap per tensor in `crates/metal`; only hastens what memory pressure does anyway |
| kernels read the native blocks (no repack) | ~3 GB (KV cache and activations; the weights are clean file pages) | the file's pages, all reclaimable | new word sources for every format, for decode and prefill and gathered; Q6_K (210 bytes) and Q8_0 (34) blocks are only 2-byte aligned. The dequantised values and chains are unchanged, so the bits are the same and testable against the planes. Load time near zero. Speed to be measured |

Only the last option lowers the footprint, and it is a kernel project for every format, not a
local change. **Implemented for Q4_K since 2026-12-19** ([MAPPED_WEIGHTS.md](MAPPED_WEIGHTS.md)): Q4_K is stored
as the file's own bytes, so its tensors are used in place from the mapping (GLM-4.7-Flash UD-Q4_K_XL: footprint
18.99 -> 4.09 GB, load 14 to 24 -> 4 to 7 s); the other formats are repacked as described here.

**Released file pages since 2026-12-18.** After each quantised tensor is repacked, the loaders
release its range of the read-only file view (`ReadOnlyMap::release` in `crates/metal`, called
from `Gguf::gguf_weight` and the generic loader, per shard). On Darwin, `madvise(MADV_DONTNEED)`,
`MADV_FREE`, `posix_madvise` and `msync(MS_INVALIDATE)` all leave a file mapping's pages in the
resident set (measured); mapping the same file range again over it (`MAP_FIXED`) drops them, and
the bytes stay readable. Float tensors view a separate mapping and are not touched. Measured with
`/usr/bin/time -l` (load plus one token; machine shared, load average 8 to 50): Qwen3-8B Q4_K_M
maximum resident set 10.13 -> 5.12 GB, Gemma 4 26B-A4B Q4_0 29.3 -> 15.0 GB, peak footprint
unchanged (7.87 / 15.76 GB), load time unchanged within noise (Gemma 4.0-5.6 s before, 3.6-4.5 s
after, interleaved). This file (the 30B MoE) was not measured again; the expected resident set is
about the 21 GB footprint.

**Load time since 6399402 (2026-12-17).** The repack is still a copy into new storage, so the
footprint and resident-set analysis above still holds. What changed is how fast it runs: tensors
under 8 MiB of blocks are repacked by a pool of up to 16 threads, one tensor per job, and larger
tensors split their rows across threads, with the bit packing inlined (`Gguf::load_model` in
`crates/rustmlx/src/gguf/model.rs`, `GgufWeight::from_blocks` in `crates/rustmlx/src/gguf_quant.rs`).
The commit reports a 2.8x faster load on a 109B model. The 11.5 s load of this 30B file was measured
before that commit and has not been measured again.

### Why the MoE's KLD is higher: selections flip on near-ties of the router logits

Measured on the first 4 WikiText chunks (2048 positions x 48 layers = 98 304 selections; 1020 scored
tokens, mean KLD 0.0021, about the 10-chunk 0.0019). llama.cpp's selections, router logits and
logits come from `scripts/moe_dump.c` (an eval callback on the installed libllama: the full
`ffn_moe_topk` and `ffn_moe_logits` per layer); `examples/moe_route_cmp.rs` compares them with
rustmlx's per layer and token.

- **The routing functions never disagree.** On the same logits, both engines' top-8 equal the exact
  ranking of the logits (computed in f64, softmax being monotone) in all 98 304 cases. The pinned
  details (f32 fixed-tree softmax, ties to the lower index) and llama.cpp's (its softmax, unspecified
  tie order) never decide a selection: no two of these probabilities tie.
- **The router logits differ, and the difference grows with depth.** The RMS difference between the
  engines' router logits is 0.0008 at layer 0, 0.010 at layer 10, 0.022 at layer 24 and 0.026 to 0.031
  over layers 30 to 47: the hidden states drift apart by rounding (different summation orders in every
  matmul and in attention), as in a dense model.
- **A selection flips when the 8th and 9th logits are closer than that difference.** 6.5 % of the
  selections differ between the engines (layer 0: 0.4 %; layers 23 to 35: 9 to 12 %), almost always by
  one expert (6255 of 6372; two experts 111 times, three 6 times). The gap between the 8th and 9th
  router logits has median 0.067 over all selections but 0.011 over the flipped ones; half of the
  selections with a gap below 0.001 flip, 31 % below 0.01, 10 % below 0.1, and none above 0.28.
- **The flips carry the KLD.** Tokens whose own position flips in no layer (23 % of the scored tokens)
  have mean KLD **0.00037** (below the dense 0.6B's 0.0006); tokens with a flip at their position have
  0.0027, rising with the number of flipped layers (1: 0.0008, 2-3: 0.0031, 4 or more: 0.0033), and
  carry **96 %** of the total.

So the extra KLD is the selection's discontinuity amplifying ordinary rounding differences: a swapped
8th expert changes the layer's output by more than rounding, and later layers carry the change on.
Neither engine's routing rules are at fault, and no choice of tie-breaking or combine order in our
definition would remove it; only matching llama.cpp's arithmetic everywhere would. Our definition
stands.

## Fine-tuning MoE models

By default, `lora_train` on MoE models adapts **attention only** (`q_proj`, `k_proj`, `v_proj`,
`o_proj`) so saved adapters stay compact and Hugging Face PEFT/Unsloth-interoperable. Opt in to
MoE expert LoRA with `--targets attn+experts`, `--targets experts`, or `--targets all-linear`
(`mlp.switch_mlp.{gate,up,down}_proj` in memory as 3-D `[E, r, in]` / `[E, out, r]` f32 adapters;
[FP_CONTRACT_MOE_LORA.md](FP_CONTRACT_MOE_LORA.md)). By default `LoraAdapter::save` writes packed 3-D
`switch_mlp.*` keys; pass `--peft-experts` to `lora_train` (or call `LoraAdapter::save_peft`) to write
standard 2-D `mlp.experts.{0..E}.*` keys for Hugging Face PEFT/Unsloth, and `LoraAdapter::load` /
`load_into` accepts both forms ([FP_CONTRACT_LORA_MERGE.md](FP_CONTRACT_LORA_MERGE.md) §4). On dense
`bf16`/`f16`/`f32` MoE checkpoints, `lora_merge` / `--save-merged` merges adapters back into
standalone safetensors (`mlp.experts.{0..E}.*` or `mlp.switch_mlp.*`, matching the source directory).
A model with a shared expert (Qwen2-MoE, Qwen3.5-MoE, and Llama 4 or `qwen4exp` GGUF files that carry
`ffn_*_shexp`) can also adapt it: `--targets shared-expert`, `attn+shared-expert`,
`experts+shared-expert`, or `attn+experts+shared-expert` (`mlp.shared_expert.{gate,up,down}_proj`;
[FP_CONTRACT_MOE_LORA.md](FP_CONTRACT_MOE_LORA.md)); on a model without one these targets are refused.
Inkling 2 has no shared expert (its routed experts take `experts` targets); Gemma 4 adapts only
attention and its dense MLP, so `experts` and `shared-expert` targets are refused there
([FP_CONTRACT_GEMMA4.md](FP_CONTRACT_GEMMA4.md) §5). The `deepseek2` family (DeepSeek, Kimi K2,
GLM-4.7-Flash), GLM-5 and `gpt-oss` refuse adapters altogether (`LlamaModel::adapter_unsupported_arch`).
Expert base weights (dense, MLX 4/8-bit, or GGUF), the router (`mlp.gate`), and the scalar
`shared_expert_gate` stay frozen during LoRA training; training (including dropout, batching, gradient accumulation, and
`modules_to_save` norms) is bit-identical on GPU and CPU (`tests/moe_lora/`, `tests/lora_merge.rs`).

Not supported yet: router training (with load-balancing loss) and full-parameter MoE fine-tuning via
`FullTrainer`, which refuses any MoE layer (use LoRA + `lora_merge` on dense MoE instead).
