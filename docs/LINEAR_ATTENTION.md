# Hybrid linear attention (Qwen3.5): research notes

What the Qwen3.5 text decoder computes, read from the reference implementations. Our pinned
definitions are in [FP_CONTRACT.md](FP_CONTRACT.md), "Linear attention (gated delta rule)"; this
file records the sources they follow and where we deliberately differ.

Sources (all read 2026-12; line numbers refer to these exact versions):

- **HF** = Hugging Face transformers 5.27.0, `transformers/models/qwen3_5/modeling_qwen3_5.py`
  (generated from `modular_qwen3_5.py`) and `configuration_qwen3_5.py`. This is the defining
  reference: the checkpoints are published for it.
- **FLA** = flash-linear-attention (`fla-core` 0.6.1), `fla/ops/gated_delta_rule/fused_recurrent.py`
  (Triton kernel) and `naive.py` (PyTorch reference).
- **mlx-lm** 0.32.2, `mlx_lm/models/qwen3_5.py`, `gated_delta.py`, `qwen3_next.py`; mlx-vlm 0.8.4
  `mlx_vlm/models/qwen3_5/` (same layer code).
- **llama.cpp** commit 1579b0254 (build 12977): `conversion/qwen.py:756` registers
  `Qwen3_5ForConditionalGeneration` (`Qwen3_5TextModel`, arch `qwen35`), `gguf-py/gguf/constants.py:653`.

## Architecture

`Qwen3_5ForConditionalGeneration` (`config.json` `model_type: qwen3_5`, text config `model_type:
qwen3_5_text`) is a vision tower plus a text decoder. Text-only inference uses the decoder alone:
tensors under `model.language_model.*`; `model.visual.*` (vision) and `mtp.*` (multi-token
prediction head) are ignored (HF `_keys_to_ignore_on_load_unexpected`, modeling:1742).
Qwen3.8-27B uses the same architecture.

| | 0.8B | 9B |
|---|---|---|
| hidden, layers | 1024, 24 | 4096, 32 |
| `layer_types` | `linear_attention` ×3, then `full_attention`, repeated (`full_attention_interval: 4`) | same |
| full attention: heads / kv heads / head_dim | 8 / 2 / 256 | 16 / 4 / 256 |
| linear attention: k heads / v heads / k dim / v dim | 16 / 16 / 128 / 128 | 16 / 32 / 128 / 128 |
| conv kernel | 4 | 4 |
| MLP | dense SwiGLU, 3584 | dense SwiGLU, 12288 |
| vocab, tied embeddings | 248320, tied | 248320, separate `lm_head` |
| rope | theta 1e7, `partial_rotary_factor` 0.25, mRoPE sections [11, 11, 10] interleaved | same |

The layer kind comes from `layer_types[i]` (HF decoder layer, modeling:937-952). mlx-lm instead
derives it from `(i + 1) % full_attention_interval != 0` (`qwen3_5.py:212`); both agree on the
published configs. We read `layer_types` and refuse unknown kinds.

### Decoder layer (HF modeling:937-994)

Pre-norm residual block, as Llama: `x += mixer(input_layernorm(x)); x += mlp(post_attention_layernorm(x))`,
then a final `norm` and the (tied or separate) head.

**Every decoder RMSNorm is zero-centred** (`Qwen3_5RMSNorm`, modeling:917-935): the stored weight
`w` is applied as `1 + w`, computed in f32: `(x.float() * rsqrt(mean(x²) + eps)) * (1.0 +
w.float())`, then cast back once (`output.type_as(x)`). This covers `input_layernorm`,
`post_attention_layernorm`, the final `norm`, and the attention `q_norm`/`k_norm`. mlx-lm folds it
into the checkpoint at load (`sanitize`, `qwen3_5.py:359-371`: `v + 1.0` on the bf16 array, which
rounds `1 + w` to bf16); HF keeps `1 + w` in f32. We follow HF: `w1 = f32(w) + 1` once at load,
then the norm in f32 and one rounding.

### Full-attention layers (HF `Qwen3_5Attention`, modeling:824-900)

- **Gated attention** (`attn_output_gate: true`): `q_proj` has `2 · H · head_dim` outputs; viewed
  as `[.., H, 2 · head_dim]` and split in half per head: the first half is the query, the second
  the gate (modeling:863-866). After attention, `o = o * sigmoid(gate)` (modeling:894), then
  `o_proj`. In bf16: sigmoid rounds to bf16, the product rounds to bf16.
- `q_norm`/`k_norm`: zero-centred RMSNorm over `head_dim`, before RoPE.
- **Partial RoPE**: rotary dim = `int(head_dim · partial_rotary_factor)` = 64 of 256
  (modeling:160); `inv_freq = 1 / theta^(arange(0, 64, 2) / 64)`. `apply_rotary_pos_emb`
  (modeling:752-786) rotates the first 64 features with `rotate_half` (split-half pairs
  `(i, i + 32)`) and passes the remaining 192 through.
- **mRoPE** (`mrope_section [11, 11, 10]`, `mrope_interleaved`): the 32 frequencies are taken
  from the temporal, height or width position stream in an interleaved pattern
  (`recomposition_frequencies`, modeling:180-190). For text, all three streams are the same
  `arange` positions (modeling:1323-1327), so every frequency sees the same position: it is
  plain RoPE over the 64 rotary dims.
- GQA, causal mask, scale `head_dim^-0.5`. HF applies RoPE with cos/sin cast to bf16 and bf16
  arithmetic; we use the f32 tables and one rounding (our RoPE definition).

### Linear-attention layers: Gated DeltaNet (HF `Qwen3_5GatedDeltaNet`, modeling:552-740)

Verified to be the gated delta rule of Qwen3-Next / FLA, with Qwen3.5-specific projection
packing. Per layer (C = 2·Hk·Dk + Hv·Dv conv channels):

1. Projections (modeling:592-597, 616-623): `in_proj_qkv` [C] (plain concatenation `[q (Hk·Dk) |
   k (Hk·Dk) | v (Hv·Dv)]`; unlike Qwen3-Next's per-key-head grouped `in_proj_qkvz`, which
   llama.cpp converts differently, `constants.py:1071`), `in_proj_z` [Hv·Dv] (output gate),
   `in_proj_b` [Hv] (beta logits), `in_proj_a` [Hv] (decay input). No biases.
2. **Short causal conv1d** (modeling:570-578, 226-324): depthwise (`groups = C`), kernel size
   `linear_conv_kernel_dim` = 4, no bias, weight `[C, 1, K]`, left padding K-1, then **SiLU**
   (`activation = hidden_act`). PyTorch `conv1d` is a cross-correlation, so output t is
   `Σ_j w[c, j] · x[t − (K−1) + j]`: tap K-1 multiplies the current token. Computed in the weight
   dtype (bf16 result), SiLU applied to the bf16 result. The **conv state** for decode is the
   last K-1 input rows `[B, C, K-1]` (`causal_conv1d_update`, modeling:226-243).
3. Split into q [Hk, Dk], k [Hk, Dk], v [Hv, Dv] per token (modeling:635-647).
4. `beta = sigmoid(b)` in the activation dtype; `g = −exp(A_log.float()) · softplus(a.float() +
   dt_bias)` in f32 (modeling:649-651). `softplus` is PyTorch's (`x` above threshold 20, else
   `log1p(exp(x))`). `A_log` and `dt_bias` are per value head.
5. **Delta rule** with `use_qk_l2norm_in_kernel=True` (modeling:653-712): inputs cast to f32;
   q and k L2-normalised, `x · rsqrt(Σ x² + 1e-6)` (modeling:326-330; FLA's kernel computes
   `x / sqrt(Σ x² + 1e-6)`, fused_recurrent.py:118-120); q scaled by `Dk^-0.5`. Grouped heads:
   value head h uses key head `h / (Hv / Hk)` (`repeat_interleave`, modeling:371, 496). State
   `S` [B, Hv, Dk, Dv] in f32 (`mamba_ssm_dtype: float32`). Per token (the recurrent form,
   modeling:521-533; identical in FLA fused_recurrent.py:130-160 and naive.py:52-61):
   ```
   S = S * exp(g_t)                      # decay first
   kv_mem = Σ_i S[i, :] * k_t[i]         # S^T k
   delta = (v_t - kv_mem) * beta_t
   S = S + k_t ⊗ delta                   # S[i, j] += k[i] · delta[j]
   o_t = Σ_i S[i, :] * q_t[i]            # S^T q with the updated state
   ```
   The output is cast back to the activation dtype.
6. **Gated RMSNorm** (`Qwen3_5RMSNormGated`, modeling:194-210) per value head over Dv, plain
   (not zero-centred) weight: `n = (o.float() * rsqrt(mean(o²) + eps)).to(dtype)`; `n = w * n`
   (bf16 product); `out = n * silu(z.float())`; `.to(dtype)`. Then `out_proj` [Hv·Dv → hidden].

**Which form is the definition.** HF runs the chunked form (`torch_chunk_gated_delta_rule`,
modeling:333-475, chunks of 64 with a UT-transform triangular solve) for prefill and the recurrent
form only for single-token decode with a cache (modeling:653). Mathematically both compute the
recurrence above; their summation orders differ (the chunked form scales q by the multiplied
`Dk^-0.5`, the recurrent one divides by `Dk^0.5`). FLA's `naive_recurrent_gated_delta_rule` and
the fused recurrent kernel are the recurrence, and so is mlx-lm (`_gated_delta_step_ops`,
gated_delta.py:385-426, and its Metal kernels, gated_delta.py:47-371, state `[B, Hv, Dv, Dk]`,
32 lanes per value column with simd-sum reductions). So **the recurrent form is the definition**;
we pin it token by token and do not use a chunked prefill (it is not bit-identical to the
recurrence).

### Cache

Per linear layer: the conv state (K-1 rows of C channels, activation dtype) and S (f32). Per
full-attention layer: the KV cache. HF `DynamicCache` with `create_recurrent_attention_mask`;
mlx-lm `ArraysCache(size=2)` for linear layers and `KVCache` otherwise (`make_cache`,
qwen3_5.py:347).

### MLP and MoE

Dense SwiGLU MLP (`Qwen3_5MLP`, modeling:900-916) for every published dense size. The A3B/A17B
MoE variants (`Qwen3_5MoeForConditionalGeneration`, `model_type: qwen3_5_moe_text`, 256 experts,
8 per token, a gated shared expert) share the hybrid decoder and swap the MLP for a sparse MoE. They
load from `qwen35moe` GGUF files and from safetensors (`qwen3_5_moe_text`, experts as per-expert 2-D
tensors, `switch_mlp`, or the `transformers` v5 fused `experts.gate_up_proj`; [moe.md](moe.md)). The
safetensors path is tested on synthetic checkpoints only
(`tests/quantize_ext/main.rs`, `hf_to_gguf_qwen35_qwen2moe_qwen3moe_qwen35moe_roundtrip_bit_identical`);
no real A3B/A17B checkpoint was tried.

## Where our definitions differ from HF (all within bf16 rounding)

Bit-for-bit equality with PyTorch is not a goal (its CPU summation orders are unspecified). We
mirror HF's rounding points where that is cheap, and fix our own order everywhere:

- Every reduction uses our fixed orders (matmul FMA chains, the 256-tree for norms, the
  32-lane butterfly in the recurrence).
- Conv: f32 products and sums in tap order, one rounding (PyTorch's bf16 conv order is
  unspecified).
- `softplus(x) = x if x > 20 else log(1 + exp(x))` with the owned `exp`/`log`: we have no
  `log1p`, so for x < −17 our softplus is 0 where PyTorch's is about `exp(x)`; the decay `exp(g)`
  is then 1 vs `1 − A·exp(x)` (a relative difference below 2^-24 · A).
- q scale: multiplied by `rsqrt(Dk)` (as HF's chunked prefill) for every token.
- RoPE: f32 tables, one rounding (HF rounds cos/sin and each product to bf16).
- Attention: our fused exact attention (HF eager/SDPA orders differ).

Measured on Qwen3.5-0.8B (details in "Status and results" below): with the
checkpoint widened to f32 on both sides, rustmlx and HF agree to 5.8e-6 of each row's max logit (KL
2e-11), so the definitions are the same; in bf16 the gap is 4.6e-2 of the row max (KL 8e-4 against HF
f32; HF's own bf16 run: 2.5e-2, KL 4e-4). To reproduce (throwaway venv with torch and transformers):

```
python scripts/peft_reference.py logits --model <dir> --tokens <ids> --out hf.json
cargo run --release -p rustmlx --example peft_logits -- <dir> <ids> ours.json
python scripts/peft_reference.py compare ours.json hf.json
```

## Status and results (v1)

Semantics: [FP_CONTRACT_LINEAR_ATTENTION.md](FP_CONTRACT_LINEAR_ATTENTION.md). `Qwen3_5ForConditionalGeneration` text decoders (Qwen3.5-0.8B ... 27B,
Qwen3.8-27B): Gated DeltaNet layers with a gated full-attention layer every 4th layer.

API: `Array::try_gated_delta_rule(q, k, v, alpha, beta, state) -> (state', y)` (f32;
`Prim::GatedDeltaRule`, `linear_attention.metal`, `reference::linear_attention`), the layer
`linear::GatedDeltaNet` (`forward(h, Option<&LinearState>) -> (out, LinearState)`), `LinearState
{ conv, s }`. `Block.mixer` is now `Mixer::{Attention(Attention), Linear(Box<GatedDeltaNet>)}` (with
`Block::attn()`/`attn_mut()`); `Config.hybrid: Option<HybridConfig>` (`layer_types`, the `linear_*`
sizes, `rotary_dim`, `attn_output_gate`, `zero_centred_norms`); `KvCache` keeps one `LinearState` per
linear layer (`KvCache::linear_state(i)`). Qwen3.5's tokenizer pattern (`\p{M}` joined to letters) is
supported.

What is exact and how it is checked (`tests/linear_attention/`):
- The recurrence is the definition (no chunked/WY prefill, which sums in another order): prefill runs
  it per value column, parallel over (b, h, j), sequential over tokens. GPU == CPU == an independent
  oracle (HF's [Dk, Dv] state layout), random and adversarial inputs (NaN/inf, decays 0/1/underflow,
  beta 0/1, subnormals, 3e38 values), T = 300, Dk 1 .. 256 off the 32-lane grid, Hv = 2·Hk.
- Chunked calls == one call == single-token decode, for the primitive and the whole model: logits and
  final conv/S states identical whatever the split (`chunk_boundaries_and_decode_equal_one_call`).
  Every call writes a new state buffer (never in place), so evaluating again after a failed evaluation gives
  a clean run's bits (`linear::tests::retry_after_a_failed_decode_eval_equals_a_clean_run`, a failure at
  every allocation of a decode step; an in-place update fails it). Same decode speed as in place (0.8B:
  38.6 ms/token both).
- In the KV cache (`kvcache.rs`: `linear_state(i)`, committed with the KV rows in `kvcache/commit.rs`): a chunked call that fails
  restores the conv and S states with the length and rows, and a retry equals a fresh run bit for bit
  (`failed_chunked_forward_restores_linear_states`, full and window modes, both streams), also under an
  injected allocation failure at every point of the call, swept, with and without a prefix: states and
  length restored, not poisoned, retry bit-identical
  (`linear::tests::chunked_forward_on_a_hybrid_is_atomic_under_allocation_failures`). A rollback that
  skips the states fails both. The checkpoint holds the pre-call state arrays (never written in place). Window, sinks and q8 modes apply to the attention layers
  only: GPU == CPU and one call == decode in each (`kv_modes_on_hybrid_models`). `kv_estimate` counts KV
  rows for the attention layers only plus the constant-size states (stored, held by a chunked call's
  checkpoint, and one multi-token call's buffers) (`kv_estimate_counts_linear_states`).
- No torn state, KV and recurrent state together (`linear::tests::chunked_forward_on_a_hybrid_is_atomic_under_allocation_failures`):
  an allocation failure swept across a chunked call in window + sinks (chunks evict visible ring rows),
  Q8, Q8 + window and full modes, empty and prefixed caches, GPU and CPU. Each rollback restores the
  length, every visible KV row (Q8 packed words included) and every conv/S state to the start of the
  call; the retry and four decode steps then equal a fresh run's logits, rows and states bit for bit.
  Mutants caught: rollback skipping the linear states; states restored to the start of the failed chunk
  instead of the call; saved ring rows not written back (dense, and Q8 on its own). No failure point
  poisons the cache on either stream (the CPU stream holds its window stores whole since KV round 3).
  The same sweep across a call that grows the KV stores (a cache 6 rows below its 256-row capacity)
  passes on both streams (`linear::tests::chunked_forward_on_a_hybrid_is_atomic_across_store_growth`).
  A multi-token call that runs as one chunk is evaluated inside `forward` (with its new states) and is
  atomic the same way: checkpoint, then roll back on an error
  (`linear::tests::unchunked_hybrid_prefill_is_atomic_under_allocation_failures`: full, window + sinks,
  Q8; empty, short, ring-wrapping and store-growing prefixes; GPU and CPU). Mutants caught: no rollback;
  no pre-call store handles (a growing call then poisons the cache). Exactly one checkpoint per call: a
  chunked call's chunks run under its checkpoint, not one each (`kvcache::checkpoints_taken`).
  `kv_estimate` counts the checkpoint of every later multi-token call (`MultiTurn`): the pre-call states,
  plus the whole KV stores on the CPU stream in window mode. Measured
  (`hybrid_call_checkpoints_are_single_and_within_the_estimate`): what an unchunked call's checkpoint
  holds, read from the cache's arrays before the call, is 6.49 MB of states (estimate 6.59 MB), plus the
  KV stores on the CPU in window mode (7.21 MB, estimate 7.31 MB); a chunked window call's peak exceeds
  the same parts as separate calls by 5.54 MB on the GPU (estimate 6.95 MB) and 0.46 MB on the CPU
  (7.31 MB).
- Measured memory (`tests/linear_memory.rs`, layers (L L L F) x 2 with 1 MiB of S per linear layer, so the
  6.3 MiB of states dominate). The live bytes a cache holds after a prompt and decode steps equal
  `kv_estimate`'s stored bytes exactly in full, window and Q8 modes, under both `KvUse` values (each state
  and KV store a page-rounded buffer; after a decode step S shares its buffer with that step's output
  row). A chunked call on a cache with states holds the pre-call states until it ends: its peak minus the
  same tokens fed as separate unchunked calls is exactly the states (6,488,064 bytes) in full and Q8 modes,
  equal to the separate calls with the states held by hand; in window mode 5.47 MB (the separate calls
  peak in their first part, before holding adds anything) plus 262 KB of saved ring rows above the
  hand-held run. All within `KvUse::MultiTurn`'s checkpoint estimate (6.59 MB full and Q8, 6.95 MB
  window); `PromptThenDecode` counts no checkpoint (its one chunked call starts from no states).
- Q8 on hybrids (`linear::tests::q8_kv_modes_leave_the_linear_layers_unaffected`, layers L L L F L F): Q8,
  Q8 + window and window give GPU == CPU on each attention layer's attention output (`KvCache::attend`
  over the cache left by a prompt and 6 decode steps), the packed KV stores, the logits and the states.
  The linear layers before the first attention layer have bit-identical conv/S states in the default and
  every other mode, after the prompt and after each decode step. The linear layer after the attention
  layer differs under Q8, as it must: it reads the quantised attention's output (a mode-level model
  difference, not a state bug).
- Named model tests: `pure_linear_model_gpu_eq_cpu` (4 linear layers), `hybrid_3_to_1_model_gpu_eq_cpu`
  (L L L F L L L F), `hybrid_model_equals_hand_forward_and_attention_mutants`,
  `long_decode_500_states_gpu_eq_cpu` (500 decode steps, logits equal every step, every conv and S
  state equal every 50 steps).
- Numeric health (`gdr_long_decode_drift_vs_f64`, Dk 128, 500 steps of realistic inputs, f32 vs an
  f64 recurrence; error relative to max |ref| / mean |ref|): step 1: S 6.1e-8 / 3.1e-8, y 1.1e-7 /
  6.9e-8; step 100: S 7.7e-8 / 4.8e-8, y 1.8e-7 / 1.3e-7; step 250: S 1.1e-7 / 4.2e-8, y 1.9e-7 /
  8.3e-8; step 500: S 9.7e-8 / 6.1e-8, y 8.8e-8 / 8.6e-8. No growth: the decayed recurrence forgets
  its rounding errors.
- Mutation checks (each caught; test in brackets). Oracle mutants [`gdr_mutants_are_detected`]: S^T k
  lane chains reversed, S^T q chains reversed, butterfly offsets reversed, S^T k as one sequential
  chain, the update `s + k·δ` with two roundings instead of one fma, the decay after the update.
  Kernel mutants, applied to `linear_attention.metal` and reverted [`gdr_gpu_eq_cpu_eq_oracle_random`]:
  S^T k chain reversed, S^T q chain reversed, unfused update, decay after update, butterfly offsets
  ascending, unfused S^T k product. Layer mutants in `linear.rs` [`layer_gpu_eq_cpu_eq_oracle_and_mutants`]:
  conv taps reversed, conv sum in reverse tap order, no q L2 norm, output gate omitted, decay without
  A; the same test's oracle mutants (taps reversed, no L2 norm, no gate). Model
  [`hybrid_model_equals_hand_forward_and_attention_mutants`]: attention gate omitted, full instead of
  partial RoPE. Tokenizer: dropping the mark rule fails `qwen35_style_matches_hf`. (Reordering the
  outer-product update over i is not a mutant: each element is one independent fma.)

Real checkpoints (M3 Ultra; `RUSTMLX_QWEN35_DIR=<dir> cargo test --release --test linear_attention -- --ignored`):
- **Qwen3.5-0.8B:** GPU == CPU bit for bit: the logits of an 18-token chat prompt, 8 greedy decode
  steps and every final conv/S state (`qwen35_real_gpu_eq_cpu`, 146 s, the CPU stream dominating).
  Greedy chat output is coherent ("What is the capital of France? Answer briefly." -> "Paris"; a
  150-token answer on learning languages). Decode 89 tok/s (25.8 before the dense matvec schedule),
  prefill 3750 tok/s at 512 tokens.
- **Qwen3.5-0.8B in every KV mode** (`qwen35_real_kv_modes_gpu_eq_cpu`, a 51-token chat prompt and
  8 greedy decode steps): full, window 32 + 4 sinks, Q8 and Q8 + window 32 + 4 sinks, each
  unchunked and with `prefill_chunk` 16 (the window evicts; with chunk 16 the 48-row ring wraps and
  each later chunk takes the rollback checkpoint). GPU == CPU bit for bit in all 8 runs: prompt
  logits, each decode step's logits, the conv/S states of all 18 linear layers, and the visible K/V
  rows of all 6 attention layers (packed words for Q8). On the GPU, chunked == unchunked and the
  cached decode == one fresh prefill of the same tokens (logits rows, states and rows) in every
  mode. 373 s (GPU part 9 s; the 8 CPU runs in parallel threads, 364 s, 16 GB peak RSS).
- **Agreement with HF transformers 5.27.0** (torch 2.15 CPU, eager attention, HF's torch fallbacks
  for the conv and the chunked delta rule; `scripts/peft_reference.py logits` against
  `examples/peft_logits` on the same 32 ids). With the checkpoint widened to f32 on both sides, rustmlx
  and HF agree to max |diff| / row max |ref| = 5.8e-6 (KL 2e-11, top-1 32/32): the definitions match
  HF's, and the bf16 gaps are rounding. bf16 rustmlx vs HF f32: row-relative max 4.6e-2 (mean 1.2e-2),
  KL mean 8.1e-4, top-1 28/32 (the 4 misses are f32 near-ties, top-2 gaps 0.02-0.2). For scale, HF's
  own bf16 vs its f32: 2.5e-2 (1.0e-2), KL 3.6e-4, 32/32; HF bf16 decode vs HF bf16 chunked prefill:
  KL 5.2e-4.
- **Qwen3.5-9B** (bf16, 18 GB, separate head): loads (vision tower and MTP head skipped), coherent
  greedy output (a structured three-sentence explanation of Rayleigh scattering). Decode 26.6 tok/s
  (37.6 ms/token, median of 20 after a 20-token prompt; 5.3 tok/s before the dense matvec schedule,
  same logits hash), prefill 496 tok/s at 512 tokens. Peak memory footprint 10.3 GB (decode, before
  and after) / 11.1 GB (prefill 512) as `/usr/bin/time -l` reports it; the weights are
  memory-mapped. GPU time per decode step (per-node profile, 36.3 ms): the dense bf16 matvecs
  29.7 ms (128 fused + the head 4.5 ms; about 530 GB/s over the 15.9 GB of weights; before: the
  tiled 64x64 kernel ran one row, 180 ms at about 90 GB/s), elementwise 3.4 ms, RmsNorm 1.3 ms, the
  24 recurrences 0.37 ms. Prefill 512: matmuls 88%, recurrences 44 ms (4.4%).
- **llama.cpp** (build 12977, commit 1579b0254) supports the architecture (`qwen35`; its converter
  registers `Qwen3_5ForConditionalGeneration`). Its BF16 GGUF of the 9B (made with its own converter):
  pp512 1081 tok/s, tg64 37.9 tok/s (`llama-bench`); tg64 41.4-42.1 in the matvec session. rustmlx:
  0.46x prefill, 0.64x decode (0.14x before the matvec schedule). The rest of the decode gap: layers
  with K = 4096 / 12288 are bound by the single chain per output (llama.cpp splits K across a
  simdgroup), plus about 5 ms of elementwise and norm steps (docs/PERFORMANCE.md, "Dense matrix-vector
  round").

Prefill recurrence cost (0.8B, 512 tokens, 18 layers): 24.4 ms before, 17.9 ms after software
pipelining the per-token loads (same ops, same bits, logits hash unchanged): about 1 ms per layer, 2 us
per token step.

### GGUF files (llama.cpp `qwen35`)

`Gguf::load_model` maps llama.cpp's `qwen35` files (sources: llama.cpp `src/llama-model.cpp`
`LLM_ARCH_QWEN35`, `gguf-py/gguf/constants.py`, and the converter at 312cf03
`convert_hf_to_gguf.py` `Qwen3NextModel` / `_LinearAttentionVReorderBase` and at 1579b02
`conversion/qwen.py`; code: `crates/rustmlx/src/gguf/hybrid.rs`).

| GGUF | Hugging Face | transform applied by the converter (undone / used as stored) |
|---|---|---|
| `blk.N.attn_qkv` + `attn_gate`, or stacked `attn_qkv_gate` (1579b02) | `linear_attn.in_proj_qkv`, `in_proj_z` | v rows (and z) in tiled head order; 1579b02 stacks [qkv \| z] by rows |
| `ssm_beta` + `ssm_alpha`, or stacked `ssm_beta_alpha` | `in_proj_b`, `in_proj_a` | tiled rows; stacked [b \| a] |
| `ssm_conv1d` (ne {K, C}, F32) | `conv1d.weight` [C, 1, K] | squeezed to [C, K]; v channels tiled |
| `ssm_dt.bias` (F32) | `dt_bias` | tiled |
| `ssm_a` (F32, no suffix) | `A_log` | **`-exp(A_log)`** with PyTorch's exp: loaded as A, used as stored |
| `ssm_norm` (F32) | `linear_attn.norm.weight` | none (not zero-centred) |
| `ssm_out` | `out_proj` | input columns tiled |
| `attn_norm`, `post_attention_norm`, `attn_q_norm`, `attn_k_norm`, `output_norm` (F32) | the zero-centred norms | **`w + 1`** in f32: applied as stored (`HybridConfig::zero_centred_norms = false`) |
| `attn_q` [2·H·hd, D] | `q_proj` (query and gate per head) | none |

Keys: `qwen35.ssm.conv_kernel` (K), `ssm.state_size` (Dk; llama.cpp also uses it as Dv),
`ssm.group_count` (Hk), `ssm.time_step_rank` (Hv), `ssm.inner_size` (Hv·Dv; we take Dv from it),
`full_attention_interval` (layer i is linear iff (i+1) % interval != 0) or, from 1579b02,
`attention.recurrent_layers` (one bool per block), checked against the tensors (`ssm_a` present);
`rope.dimension_count` (the rotary dims, used as stored: even, 2..=head_dim; without it, head_dim × the
table's 0.25 for `qwen35`);
`rope.dimension_sections` (mRoPE, which reduces to plain RoPE for text) is ignored;
`nextn_predict_layers`: that many multi-token-prediction blocks follow the decoder in `block_count`
(1579b02 exports the MTP head) and are skipped on `qwen35` / `qwen35moe` (the decoder is
`block_count - nextn_predict_layers` layers; `Gguf::load_model`). `qwen4exp` instead loads its one
NextN block (`blk.40`) as an MTP head for speculative decoding ([FP_CONTRACT_QWEN4.md](FP_CONTRACT_QWEN4.md)). The attention output gate is always on.

Every tensor is converted to f32 before these transforms, so `w + 1` is exactly our `f32(w) + 1`. The
tiled value-head order (Hk < Hv: stored head `r·Hk + g` = Hugging Face head `g·(Hv/Hk) + r`) is undone
exactly: whole rows (also block-quantised rows), and a dense `ssm_out`'s columns. A block-quantised
`ssm_out` cannot have its columns moved, so the layer's output heads are put into tiled order before it
(`GatedDeltaNet::out_tiled`, a bit copy, set per layer: a file may mix quantised and float `ssm_out`
tensors); its chain then runs over the file's column order, a defined
difference from the checkpoint (quantised files have no checkpoint to equal anyway). 1-D tensors and the
conv keep their stored f32 (the safetensors path computes the norms in f32 too); matrices take the
embedding's dtype.

Results (Qwen3.5-0.8B, Hk = Hv = 16, converted with llama.cpp 1579b02's converter, which writes the
stacked layout and the MTP block):
- **BF16 file == the safetensors checkpoint, bit for bit, GPU and CPU**, once A is the same: llama.cpp's
  `ssm_a` differs from our `neg(exp(f32(A_log)))` in 27 of the 288 A values (PyTorch's exp is not the
  owned exp); with the GGUF's A put into the safetensors model the logits are identical
  (`tests/gguf_moe/real.rs`, `real_qwen35_bf16_gguf_equals_safetensors`). Greedy: "The capital of
  France is Paris."
- **Qwen3.5-9B BF16** (Hk = 16 < Hv = 32: the tiled value heads are undone in every linear layer): GPU
  logits == the safetensors checkpoint's on a 16-token prompt, bit for bit, even before A is substituted
  (71 of 768 A values differ, each by 1 ulp, and change no bf16 logit there); coherent greedy output.
- **Q8_0** (`llama-quantize`): GPU == CPU logits, the same greedy answer. Decode 201 tok/s (4.96 ms per
  token, `bench_decode`) vs llama.cpp 269 tok/s (`llama-bench` tg64): 0.75x. Peak footprint 1.94 GB.
- Synthetic files (`tests/gguf_moe/hybrid_models.rs`: both converter layouts, Hv = 3·Hk so the tiled
  order is not its own inverse) == the safetensors checkpoint bit for bit; each of these loader mutants
  fails them: `ssm_a` read as `A_log`, conv taps reversed, conv v channels not un-tiled, the un-tiling
  inverted, norms + 1 applied twice, norms rounded to bf16, a quantised `ssm_out`'s input not tiled.
- Supported alongside this: the `"qwen35"` and `"qwen4"` GGUF pre-tokenizers (`tokenizer.ggml.pre`, `\p{M}` probed from `llama-tokenize`), multi-shard `*-00001-of-0000N.gguf` split files, `qwen35moe` GGUF files, and `qwen4exp` (`Qwen4-35B-A3B`) GGUF files (4-stream hyper-connections, QSA lightning-indexer sparse attention, demand-paged sliced 160M-row N-gram `per_layer_token_embd`, `sigmoid`-gated Gated DeltaNet, and `SparseMoe` + packed expert LoRA; [FP_CONTRACT_QWEN4.md](FP_CONTRACT_QWEN4.md)).

### Open issues (v1)
- **Dense bf16 decode.** Done (`matvec.metal`, one chain per output, a fusion head): 9B 5.3 -> 26.6
  tok/s. Further gains need a faster chain step (T2-safe) or a dense split-K (a contract change;
  options in docs/PERFORMANCE.md, "Dense matrix-vector round").
- **Recurrence speed.** Decode is fused: for B = 1 and T <= 8 (cached decode and MTP verify) a GDN
  layer runs 3 dispatches besides its projections, `gdn_pre_t1` (conv + SiLU, q/k L2 norm, beta,
  alpha), the T = 1 recurrence `rx_gdr_t1_f32` and `gdn_post_norm_t1` (norm, gate, head reorder), all
  0-ULP T2 (`gdn_decode.metal`, `crates/rustmlx/src/linear/fused_t1.rs`); batched serve decode (B >= 2)
  has its own pointer-array kernels in the same file. A LoRA adapter on the layer keeps the fused
  path: the input projections are adapted before `gdn_pre_t1`, and with an adapter on `out_proj`
  the post kernel emits the Hugging Face head order so the adapted projection runs as on the
  unfused path (bit-identical, `lora_adapted_hybrid_decode_takes_the_fused_path_bit_exactly`; a
  synthetic 8-layer, 6-GDN, D = 1024 bf16 model with an all-linear r = 8 adapter decodes in 244
  instead of 270 dispatches, 2.7 instead of 3.1 ms per token on an M-series GPU). Prefill
  chunks (T > 8) keep the bulk path, where one simdgroup per value column re-reads q and k per column;
  sharing them through threadgroup memory, or packing several columns per simdgroup with the same lane
  order (mlx-lm packs 8 rows into a simdgroup, `gated_delta.py:247`), would cut prefill time.
- **Not supported:** `qwen4` HF safetensors (`qwen4exp` GGUF files are supported) and `Qwen3-Next` (`qwen3_next` / `qwen3next`). Second-order gradients through the recurrence: refused (`Error::Unsupported`). LoRA and
  first-order autodiff are supported ([lora.md](lora.md#hybrid-models-qwen35),
  [FP_CONTRACT_LINEAR_ATTENTION_GRAD.md](FP_CONTRACT_LINEAR_ATTENTION_GRAD.md)). mlx-lm conversions (conv weights [C, K, 1], norms
  already shifted by 1) are detected and load (`mlx_converted_layout_loads`, synthetic); no real MLX
  Qwen3.5 checkpoint was tried.
- **bf16 agreement (audited, closed).** In `f32`, `rustmlx` and HF agree to `5.8e-6` (`KL = 2e-11`,
  top-1 `32/32`), confirming identical mathematical definitions. An ablation on `Qwen3.5-0.8B`
  (`torch 2.12.0`, `transformers 5.9.0` eager CPU vs `examples/peft_logits`, 27-token multi-turn
  sequence) traced every `bf16` divergence source against HF `f32`:
  - `rustmlx bf16 vs HF f32`: `KL_mean = 5.57e-4` (`KL_tok0 = 2.10e-3`, `KL_rest = 4.97e-4`),
    row-relative max `2.43e-2` (mean `1.13e-2`), top-1 `26/27`.
  - `HF bf16 (64-token WY chunked prefill) vs HF f32`: `KL_mean = 5.42e-4` (`KL_tok0 = 1.95e-3`,
    `KL_rest = 4.88e-4`), row-relative max `2.23e-2` (mean `1.10e-2`), top-1 `26/27`.
  - `HF bf16 (token-by-token recurrent decode) vs HF f32`: `KL_mean = 5.14e-4` (`KL_tok0 = 1.95e-3`,
    `KL_rest = 4.59e-4`), row-relative max `2.23e-2` (mean `1.13e-2`), top-1 `27/27`.
  - `rustmlx bf16 vs HF bf16 (recurrent)`: `KL_mean = 6.52e-4` (`KL_tok0 = 8.99e-4`, `KL_rest = 6.42e-4`).
  Token 0's elevated `KL ~ 2e-3` (~4x `KL_rest`) occurs identically in HF's own `bf16` run (`1.95e-3`
  vs `2.10e-3`: the unconditioned initial position has high output entropy across `V = 248,320`
  after 24 layers of `bf16` residual/projection rounding). Across `t >= 1`, `rustmlx bf16` (`4.97e-4`)
  and `HF bf16` (`4.88e-4` chunked, `4.59e-4` recurrent) sit at the same `bf16` noise floor; the
  residual `rustmlx bf16 <-> HF bf16` spread is purely two independent `bf16`-rounded summation
  schedules (our deterministic left-fold matmul/matvec + `f32` RoPE/conv/SwiGLU vs PyTorch BLAS
  blocked GEMM + `bf16` RoPE/SwiGLU intermediates) at equal radius from the `f32` truth. No code
  change is desirable (matching PyTorch's unspecified CPU BLAS summation tree would break `T2`).

## Not supported (notes)

- **Qwen3.5-MoE HF safetensors** (A3B/A17B, `Qwen3_5MoeForConditionalGeneration`, `model_type: qwen3_5_moe_text`): no longer refused. Float checkpoints load, including the v5 fused `experts.gate_up_proj` layout (synthetic tests only; see "MLP and MoE"); MLX-quantised fused experts are refused. `qwen35moe` GGUF files load too.
- **Qwen3-Next** (`qwen3_next`): same gated delta rule, but `in_proj_qkvz`/`in_proj_ba` are
  grouped per key head and every MLP is MoE: refused.
- **Qwen4 (`qwen4exp` GGUF vs HF safetensors):** `qwen4exp` GGUF files (`Qwen4-35B-A3B`, single-file or multi-shard split) are supported for inference and LoRA / packed-expert QLoRA ([FP_CONTRACT_QWEN4.md](FP_CONTRACT_QWEN4.md)); HF safetensors `qwen4_text` / `qwen4_exp` checkpoints remain unsupported until split/un-fused expert loading is added.
