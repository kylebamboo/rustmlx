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
8 per token, a gated shared expert) are a separate architecture; we refuse them (notes below).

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

Measured on Qwen3.5-0.8B (details in [ROADMAP.md](ROADMAP.md), "Hybrid linear attention"): with the
checkpoint widened to f32 on both sides, rustmlx and HF agree to 5.8e-6 of each row's max logit (KL
2e-11), so the definitions are the same; in bf16 the gap is 4.6e-2 of the row max (KL 8e-4 against HF
f32; HF's own bf16 run: 2.5e-2, KL 4e-4). To reproduce (throwaway venv with torch and transformers):

```
python scripts/peft_reference.py logits --model <dir> --tokens <ids> --out hf.json
cargo run --release -p rustmlx --example peft_logits -- <dir> <ids> ours.json
python scripts/peft_reference.py compare ours.json hf.json
```

## Not supported (notes)

- **Qwen3.5-MoE** (A3B/A17B): MoE MLP with 256 experts, top-8, normalised, plus a shared expert
  with a sigmoid gate (Qwen3-Next's `SparseMoeBlock`). Our MoE layer covers this shape (Qwen2-MoE
  shared expert), but the checkpoint layout (fused `gate_up_proj` expert tensors in HF v5
  format) and the interaction with linear layers are untested: refused with a clear error.
- **Qwen3-Next** (`qwen3_next`): same gated delta rule, but `in_proj_qkvz`/`in_proj_ba` are
  grouped per key head and every MLP is MoE: refused.
- **Qwen4** (`qwen4_text`, transformers `models/qwen4`): keeps Gated DeltaNet layers but adds
  hyper-connections (several residual streams mixed by learned gates, `Qwen4TextGatedResidual`),
  an indexed sparse attention (`Qwen4TextQSAIndexer`: a token indexer selects a top-k budget of
  keys for the attention layers, `layer_types` `indexed_attention`), and in the experimental
  variant (`qwen4_exp`) n-gram/per-layer embeddings. Each needs its own contract section first.
