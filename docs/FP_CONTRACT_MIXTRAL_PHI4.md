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
- **Bit-exactness:** `0` ULP `GPU == CPU`, `0` ULP across all four `F32` layout representations, and `0` ULP cached decode == full prefill. Ambiguous or mixed layouts fail closed.

### 1.1 Uniform sliding window (Mistral and Mixtral v0.1, Phi-3, GGUF)

- **Configuration:** `model_type` `mistral`, `mixtral` or `phi3` (HF `Phi3Model`, like `MistralModel`, builds the sliding-window causal mask `kv_idx > q_idx - W` whenever `sliding_window` is set), no `layer_types`, `use_sliding_window` absent, and `sliding_window = W` non-null with `W < max_position_embeddings` (or that key absent): `Config::sliding_window = Some(W)`. Null, or `W >= max_position_embeddings`, is full attention. GGUF: `{arch}.attention.sliding_window = W > 0` with `W < context_length` (or no `context_length`) on `llama` (also `mistral3` / `ministral3`) and `phi3`, without a `sliding_window_pattern` (refused). `qwen2`, `qwen3`, `qwen2moe`, `qwen3moe`, `qwen35` and `qwen35moe` ignore the key (full attention, bit-identical to the file without it): HF's Qwen configs keep `sliding_window` inactive unless `use_sliding_window` is set, which GGUF does not record, and the reference converter does not write the key for them. The GGUF reference ignores the key on `llama` and `phi3`; its converter writes it for `phi3` (Phi-3-mini: 2047), not for `MistralForCausalLM`. Gemma 4, Muse-Glimmer, Llama 4, Inkling 2 and gpt-oss read their own per-layer windows; `qwen4exp` and the MLA architectures refuse an active one. Other active windows (Qwen2/3 `use_sliding_window`, `layer_types` `sliding_attention`) stay refused.
- **Mask:** every attention layer is `AttnMask::Causal { offset, window: W }`: query position `p` sees key `j` iff `j <= p` and `p - j < W` (HF's sliding-window causal mask). Masked keys contribute exactly `0`, so the last position's logits are bit-identical under any change to tokens more than `L * (W - 1)` positions back.
- **Cache:** the default cache keeps every row (as Gemma 4's SWA layers) and passes `W` as the per-layer window to the cached attention (exact, flash, T1 prefill and split-K decode slice from the 256- / 128-aligned window start). `--kv-window N` with `N <= W` and no sinks runs the ring instead (its mask already hides every key `W` hides; a different model when `N < W`). Wider windows, sinks, `--kv-quant` on a full cache and context shift are refused (`Error::Unsupported`).
- **Bit-exactness:** exact path `GPU == CPU ==` the scalar `reference` (F32, `0` ULP); cached one-shot, chunked prefill, decode past the window, batched decode and residual taps `==` the cacheless forward (`0` ULP, F32 KV store); flash `GPU == CPU`; the GGUF `llama` twin and a `phi3` config with the same weights `==` the Mistral safetensors logits (`0` ULP); LoRA training (losses, gradient norms, adapter weights) `GPU == CPU` with the last target's loss gradient bit-identical when a token outside its receptive field changes. Evidence: `crates/rustmlx/tests/mistral_swa.rs`.

## 2. Phi-4 / Phi-3 (`model_type = "phi3"`, GGUF `general.architecture = "phi3"`)

- **Configuration & RoPE:**
  - `model_type = "phi3"` (`Phi3ForCausalLM`, e.g. `microsoft/phi-4` 14B with `rope_theta = 250000.0`, 16k native context) and GGUF `general.architecture = "phi3"`.
  - Uses NeoX split-half RoPE (`traditional = false`); GGUF `phi3` QKV rows are stored un-permuted by `llama.cpp` (`LLAMA_ROPE_TYPE_NEOX`), so no row un-permutation is applied. LongRoPE frequency-factor tensors (`rope_factors_{long,short}.weight`) fail closed with `Error::Unsupported`.
- **Fused Projections (`Projections::Fused`):**
  - `self_attn.qkv_proj` / GGUF `blk.{i}.attn_qkv` (`[q_dim + 2 * kv_dim, D]`): one matmul sliced along the output axis into `(Q [q_dim], K [kv_dim], V [kv_dim])`.
  - `mlp.gate_up_proj` / GGUF `blk.{i}.ffn_up` (`[2 * I, D]`): one matmul sliced into `(gate [I], up [I])` fed to `swiglu(gate, up)`.
  - Because every output column in `matmul`, `quantized_matmul`, and `gguf_matmul` has its own independent per-column reduction chain, `Projections::Fused` is `0`-ULP bit-identical to separate `(q_proj, k_proj, v_proj)` and `(gate_proj, up_proj)` projections on both GPU and CPU, and participates directly in LoRA / QLoRA / DoRA / adapter merging.
- **Evidence:** `crates/rustmlx/tests/mixtral_phi4.rs` (sliding window: `crates/rustmlx/tests/mistral_swa.rs`).

## 3. Training and conversion scope

- **LoRA / QLoRA / DoRA:** both families train adapters (Mixtral MoE expert targets as in [FP_CONTRACT_MOE_LORA.md](FP_CONTRACT_MOE_LORA.md)).
- **Full fine-tuning (`rustmlx full-train`):** Mixtral is refused (`FullTrainer` refuses every MoE layer). Dense Phi-4 safetensors pass the same dense checks as Llama / Qwen (fused `qkv_proj` / `gate_up_proj` included) but have no full-train test.
- **HF -> GGUF conversion (`rustmlx quantize --input <hf-dir>`):** `MistralForCausalLM`, `MixtralForCausalLM` and `Phi3ForCausalLM` (and Gemma) are refused (`hf_to_gguf` converts only `LlamaForCausalLM`, Qwen2/3, Qwen2/3-MoE and Qwen3.5 / Qwen3.5-MoE). Already-converted float `llama` (Mixtral) and `phi3` GGUF files can be quantised, with the reference's K-quant mix rules for both architectures.
