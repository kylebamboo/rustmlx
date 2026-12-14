# FP Contract: Mixtral & Phi-4 Loaders

Part of [FP_CONTRACT.md](FP_CONTRACT.md).

## 1. Mixtral (`model_type = "mixtral"`, GGUF `llama` with `expert_count > 0`)

- **Configuration:**
  - Hugging Face / `mlx-lm` `config.json`: `model_type = "mixtral"`, `num_local_experts = E` (`1 <= E <= 4096`), `num_experts_per_tok = k` (default `2`, `1 <= k <= E`), per-expert SwiGLU width `moe_intermediate_size` else `intermediate_size`, and top-`k` softmax renormalisation `norm_topk_prob` (default `true`: `softmax_f32 -> top_k -> w / sum(w)`).
  - GGUF (`general.architecture = "llama"` with `llama.expert_count > 0`): per-expert width `llama.expert_feed_forward_length` if present, else `llama.feed_forward_length` directly (not divided by `expert_used_count`, matching `llama.cpp` `conversion/llama.py` and `src/models/llama.cpp`); `norm_topk_prob` defaults to `true` unless `llama.expert_weights_norm` overrides it; `attn_q` and `attn_k` rows are un-permuted on load from interleaved RoPE order to NeoX split-half order (exact row reordering, float and block-quantised alike).
- **SafeTensors & GGUF weight layouts (all map to identical Tier-2 `SparseMoe` forward graphs):**
  1. Standard HF per-expert 2-D `model.layers.{i}.block_sparse_moe.experts.{0..E}.{w1,w3,w2}.weight` (`w1` = gate, `w3` = up, `w2` = down), dense or MLX 4/8-bit affine quantised.
  2. `mlx-lm` packed 3-D `model.layers.{i}.block_sparse_moe.switch_mlp.{gate_proj,up_proj,down_proj}`, dense or MLX affine quantised.
  3. HF `transformers >= 5.0` fused 3-D `model.layers.{i}.block_sparse_moe.experts.{gate_up_proj,down_proj}`.
  4. Modern GGUF 3-D `blk.{i}.ffn_{gate,up,down}_exps.weight` and legacy split 2-D `blk.{i}.ffn_{gate,up,down}.{0..E}.weight` (any float or supported GGUF block-quantised format, including `IQ3_XXS` and `IQ3_S`).
- **Bit-exactness:** `0` ULP `GPU == CPU`, `0` ULP across all four `F32` layout representations, and `0` ULP cached decode == full prefill. Ambiguous or mixed layouts and active sliding-window attention (`sliding_window < max_position_embeddings`) fail closed.

## 2. Phi-4 / Phi-3 (`model_type = "phi3"`, GGUF `general.architecture = "phi3"`)

- **Configuration & RoPE:**
  - `model_type = "phi3"` (`Phi3ForCausalLM`, e.g. `microsoft/phi-4` 14B with `rope_theta = 250000.0`, 16k native context) and GGUF `general.architecture = "phi3"`.
  - Uses NeoX split-half RoPE (`traditional = false`); GGUF `phi3` QKV rows are stored un-permuted by `llama.cpp` (`LLAMA_ROPE_TYPE_NEOX`), so no row un-permutation is applied. LongRoPE frequency-factor tensors (`rope_factors_{long,short}.weight`) fail closed with `Error::Unsupported`.
- **Fused Projections (`Projections::Fused`):**
  - `self_attn.qkv_proj` / GGUF `blk.{i}.attn_qkv` (`[q_dim + 2 * kv_dim, D]`): one matmul sliced along the output axis into `(Q [q_dim], K [kv_dim], V [kv_dim])`.
  - `mlp.gate_up_proj` / GGUF `blk.{i}.ffn_up` (`[2 * I, D]`): one matmul sliced into `(gate [I], up [I])` fed to `swiglu(gate, up)`.
  - Because every output column in `matmul`, `quantized_matmul`, and `gguf_matmul` has its own independent per-column reduction chain, `Projections::Fused` is `0`-ULP bit-identical to separate `(q_proj, k_proj, v_proj)` and `(gate_proj, up_proj)` projections on both GPU and CPU, and participates directly in LoRA / QLoRA / DoRA / adapter merging.
- **Evidence:** `crates/rustmlx/tests/mixtral_phi4.rs`.
