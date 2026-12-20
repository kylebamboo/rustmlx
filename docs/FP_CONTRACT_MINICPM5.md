# FP contract: MiniCPM5-MoE

Tier T2 (`GPU == CPU`, 0-ULP) contract of the `minicpm5_moe` GGUF architecture (MiniCPM5-15B-A2.5B: 28 blocks,
GQA 32/2 heads of 128, a dense first block and 27 sigmoid-routed MoE blocks with 160 experts, 16 used, and one
shared expert). It runs on the generic decoder (`nn/model.rs`) with the existing MoE layer; the new parts are
the attention output gate's tensor layout, the tokenizer and the tool-call family. General rules:
[FP_CONTRACT.md](FP_CONTRACT.md).

## 1. Architecture

- Attention: the Hugging Face `q_proj` has `2 * H * head_dim` rows, per head `[query | gate]`; the output is
  `o_proj(attn * sigmoid(gate))`. The converter writes `attn_q` and `attn_gate` as separate tensors; the loader
  joins them back per head (`gguf/minicpm5.rs`, whole rows: exact for any block format, both must have the same
  type) and sets the layer's output gate. RoPE is NEOX style on all 128 dimensions (theta 5 000 000), no q/k
  norm, no bias, scale `1/sqrt(128)`.
- MoE (blocks 1..27): `s = sigmoid(router(x))` in f32, the top 16 of `s + exp_probs_b`, weights `s` at the
  selected ids divided by their sum (`expert_weights_norm`) times `expert_weights_scale` (3.66), plus the shared
  expert (SiLU MLP of width 512, ungated). `exp_probs_b` stays f32 under any activation dtype. Block 0 is a dense SiLU MLP (8192). This is the V3 routing of
  `moe::route_v3`. `expert_gating_func` must be sigmoid (2, or absent); softmax and grouped selection are refused.
- Refused: sliding windows, partial RoPE, RoPE scaling; LoRA / IA3 adapters (the gated `q_proj` has twice the
  width the adapter geometry assumes), reported as "MiniCPM5 (gated attention)".

## 2. Tokenizer

`tokenizer.ggml.model = gpt2`, `pre = minicpm5`: digit runs are cut into groups of 1 to 3 first, then each piece
between them goes through the Llama 3 branches (contractions, one optional prefix character plus letters,
punctuation with line breaks, blanks), with merges ignored for whole-token matches. The two-pass order matters
(`"  123"` is one blank piece here, two for Llama 3). The ids equal llama.cpp's on 46 corpus strings in three
parse modes (`tests/minicpm5.rs`, ignored test with `RUSTMLX_MINICPM5_VOCAB`).

## 3. Chat template and tool calls

ChatML with `<think>` blocks as for Nanbeige. Calls are `<function name="fn"><param name="k">v</param></function>`
(one after another, a `\n` between), a value with `<`, `&` or a newline in `<![CDATA[...]]>` (a literal `]]>` is written as `]]]]><![CDATA[>`, and the parser skips CDATA when looking for `</function>`), results in a
user turn of `<tool_response>` blocks. `<function`, `</function>`, `<param` and `</param>` are control tokens of
the vocabulary: they are kept in the decoded answer (`IN_BAND_TOOL_TOKENS`) so the parser and the grammar see them.
The `MiniCpm` tool family (`serve/tools`) is chosen from the template; strict and forced tools get a grammar
(`param` names from the schema, values up to `</param>`). The template renders byte for byte as Python jinja2
(synthetic stand-in committed, the real one checked locally, `tests/real_template_local.rs`).

## 4. Tests

`tests/minicpm5.rs`: a tiny random model (hidden 32, 4 heads, 2 KV heads, 8 experts, 3 blocks) against
transformers' float64 `MiniCPM5MoeForCausalLM` (`scripts/gen_minicpm5_fixture.py`) to 3e-6 in the logits, GPU == CPU,
prefill == decode; the tool family's parser, history rendering and grammar; the template; the tokenizer.
Measurements against llama.cpp: [EVAL.md](EVAL.md), "MiniCPM5-15B-A2.5B".
