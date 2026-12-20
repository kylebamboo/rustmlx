# FP contract: Kimi-Linear (KDA + NoPE MLA hybrid)

Tier T2 (`GPU == CPU`, 0-ULP) contract of the `kimi-linear` GGUF architecture (Moonshot
Kimi-Linear-48B-A3B-Instruct / Base): 27 blocks, 20 Kimi Delta Attention (KDA) layers and 7 MLA layers
(every 4th block, and the last), a dense first block and 26 sigmoid-routed MoE blocks with one shared
expert. Code: `crates/rustmlx/src/gguf/kimi_linear.rs` (metadata and loader), `glm5/model.rs` (the
decoder, shared with GLM-5), `serve/tools/` (the tool family). General rules: [FP_CONTRACT.md](FP_CONTRACT.md).

## 1. Architecture

A block is `x = x + mixer(RMSNorm(x))`, then `x = x + ffn(RMSNorm(x))` (`attn_norm`, `ffn_norm`), then the
final RMSNorm and the LM head. There is no embedding scale and no RoPE anywhere.

- **Layer kinds** come from `attention.head_count_kv[i]` (an array of `block_count` values): 0 is a KDA
  layer, anything else an MLA layer. Metadata read: `kda.head_dim` (128), `ssm.conv_kernel` (4),
  `attention.head_count` (32, the KDA heads too), `attention.kv_lora_rank` (512),
  `attention.key_length_mla` (192 = 128 nope + `rope.dimension_count` 64), `attention.value_length_mla`
  (128), `leading_dense_block_count` (1), the MoE keys (`expert_count` 256, `expert_used_count` 8,
  `expert_feed_forward_length` 1024, `expert_shared_count`, `expert_weights_scale` 2.446,
  `expert_gating_func` 2). `attention.key_length` / `value_length` (576 / 72 in the released files) are not
  read. A missing or scalar `head_count_kv`, a missing `kda.head_dim` or `ssm.conv_kernel`, softmax
  routing, an absent `expert_gating_func`, an explicit `expert_weights_norm = false` and any tensor not listed in section 5 are refused when the file is opened.
- **KDA** (per head `h`, head size `d = 128`, input `x = RMSNorm(h_in)`), all in f32:
  1. `q, k, v = {q,k,v}_proj(x)`, each through its own causal depthwise convolution over `[previous 3
     rows | row]` (4 taps in order, products and sums rounded separately) and SiLU. The three
     convolution weights (`ssm_conv1d_{q,k,v}`, `[1, 4096, 1, 4]` or `[4096, 1, 4]`) are joined into one
     `[3 * 4096, 4]` at load, and the three projections run separately (a file mixes Q4_0 and Q8_0
     among them) and are joined on the channel axis, so the conv state is one `[B, 3, 3 * 4096]` window;
  2. `q, k` are L2-normalised per head (`x * rsqrt(sum(x^2) + 1e-6)`), `q` is scaled by `d^-0.5`;
  3. the decay is per channel: `g = ssm_a * softplus(ssm_f_b(ssm_f_a(x)) + ssm_dt.bias)` with
     `ssm_a = -exp(A_log)` as the converter stores it (per head), and `alpha = exp(g)`; `beta =
     sigmoid(ssm_beta(x))` per head;
  4. the gated delta rule, `S = alpha * S` per key channel, `u = beta * (v - k S)`, `S += k u^T`,
     `o = q S`, the token-sequential channel-wise-decay recurrence the GLM-5 KDA layers run
     (`crate::glm5::kda_recurrence_mode`, T2 kernel pair `gdr_kda_f32`; T1 under `--fast`);
  5. `o = RMSNorm(o) * ssm_norm * sigmoid(ssm_g_b(ssm_g_a(x)))` per head (sigmoid, not SiLU, gate),
     then `attn_output`.

  Per layer and sequence the state is the conv window plus `S` (`[32, 128, 128]` f32, 2 MB), in the
  cache's linear-state slots: 40 MB for the 20 layers whatever the context.
- **MLA** is the `deepseek2` weight-absorbed latent attention (`attn_q` direct, no `q_lora`;
  `attn_kv_a_mqa`, `attn_kv_a_norm`, `attn_k_b` / `attn_v_b` or the older fused `attn_kv_b`) with **no
  rotary embedding**: the 64 "rope" dimensions of the query and of the shared key are used as they are
  (`mla_use_nope`). The score scale is `1/sqrt(192)`. The cache is the single-head latent `[B, 1, T, 512 + 64]`.
- **MoE** (blocks 1..26): `s = sigmoid(router(x))` (f32), the top 8 of `s + exp_probs_b` (one group),
  weights `s` at the selected ids divided by their sum (`+ 1e-20`) times 2.446, plus the shared expert
  (a SiLU MLP of width 1024, no gate). Block 0 is a dense SiLU MLP (9216). This is `route_v3` as for
  `deepseek2`.

## 2. Tool calls and the chat template

The template (`<|im_user|>` / `<|im_assistant|>` / `<|im_system|>` turns ending in `<|im_end|>`, tool
declarations as a `tool_declare` system turn, tool results as `## Return of <id>`) is rendered by the
Jinja engine byte for byte as Python jinja2 (`tests/kimi_linear/template.rs`). The server's `Kimi` tool
family reads and writes `<|tool_calls_section_begin|>` `<|tool_call_begin|>functions.NAME:IDX`
`<|tool_call_argument_begin|>{json}<|tool_call_end|>` ... `<|tool_calls_section_end|>`; response call ids
are `functions.NAME:IDX`, the form the template writes back into the history. Strict and forced tools get
a grammar (the index is any digits). The family is chosen from the vocabulary's section tokens, so it
also serves Kimi K2.

## 3. Tests

`tests/kimi_linear/`: `ref_files.rs` runs a tiny random model (committed under
`tests/fixtures/kimi_linear_tiny/`, built by `scripts/gen_kimi_linear_fixture.py` in the converter's
layout, with the up-projection both split and fused) against a float64 PyTorch reference of the Hugging
Face slow path: the residual stream after every block and the logits agree within 1e-4, GPU == CPU bit for
bit, a cached prefill equals token-by-token decode. `contract.rs` pins the fail-closed loading rules,
`template.rs` the chat template, `tokenizer.rs` (ignored, `RUSTMLX_KIMI_VOCAB`) the GGUF `kimi-k2` pre-tokenizer against llama.cpp's ids. `tests/tool_formats.rs` covers the tool family.

## 4. Not supported

LoRA adapters, residual steering and tapping, `excise` and the context shift are refused as on the GLM-5
hybrid this shares a decoder with (the KDA layers keep no per-step state snapshots to rewind), and no MTP
head is read. Softmax expert routing and Kimi-Linear files that carry `nextn` layers or a fused `attn_qkv`
are refused. The MLA layers' `q_lora_rank` path loads but no released file uses it.

## 4b. Measured

Q4_0 48B-A3B against llama.cpp (perplexity 12 x 512, KLD, chat, speed): [EVAL.md](EVAL.md#kimi-linear-48b-a3b-kimi-linear-q4_0-gguf-llamacpp-master-of-2026-12-19).
Perplexity within 0.03 % (Fast) / 0.17 % (Exact), mean KLD 0.0019, same top token 98 %.

## 5. Tensors

`token_embd`, `output_norm`, `output`; per block `attn_norm`, `ffn_norm`; KDA: `attn_{q,k,v}`,
`ssm_conv1d_{q,k,v}`, `ssm_f_{a,b}`, `ssm_g_{a,b}`, `ssm_beta`, `ssm_a`, `ssm_dt.bias`, `ssm_norm`,
`attn_output`; MLA: `attn_q` (or `attn_q_a`, `attn_q_a_norm`, `attn_q_b`), `attn_kv_a_mqa`,
`attn_kv_a_norm`, `attn_k_b` + `attn_v_b` or `attn_kv_b`, `attn_output`; dense: `ffn_{gate,up,down}`;
MoE: `ffn_gate_inp`, `exp_probs_b.bias`, `ffn_{gate,up,down}_exps`, `ffn_{gate,up,down}_shexp`.
