# FP Contract: Multi-Family Bidirectional Encoders & Unigram Tokenizer

Part of [FP_CONTRACT.md](FP_CONTRACT.md) and extends [FP_CONTRACT_BERT.md](FP_CONTRACT_BERT.md).

## 1. Bidirectional Sliding-Window Attention (`AttnMask::BidirectionalWindow`)

- **Visibility predicate (`reference::attention::Mask::BidirectionalWindow { half_window }`):**
  Key `j` is visible to query `i` iff `|i - j| <= half_window`.
  - Masked scores receive `+0.0` if visible else `-inf` with the exact same rounding sequence as `Mask::Causal`: `s_j = R(R(R(dot(q, k)) * R(scale)) + mask_j)`.
  - Encoded in `RxAttnParams::masked = 2u`, `RxAttnParams::window = half_window`. Causal-skip (`flag[0]`) is strictly restricted to `masked == 1u` so bidirectional windows never skip keys `j > i`.
  - Only the default attention (`Array::try_attention`, decode and prefill schedules) implements it. The opt-in flash attentions (`try_flash_attention`, `try_fast_flash_attention`, `try_fast_flash_attention_q8`) refuse it with `Error::Unsupported` on every device: their kernels implement only the causal window, so a GPU run would not match the CPU stream.
- **Biased bidirectional attention (`rustmlx::bert::bidirectional_attention`):**
  - When no additive bias or ragged key-padding mask is present, dispatches directly to `Array::try_attention` (`Prim::Attention`).
  - When an additive `F32` bias (ALiBi `[1, H, T, T]`, T5 relative position bias `[1, H, T, T]`) and/or ragged key-padding mask (`[B, 1, 1, T]`) is present, evaluates `softmax(f32(Q) @ f32(K)^T * scale + window_mask + bias + key_mask) @ f32(V)` in `F32` and casts once back to the activation dtype (`0`-ULP `GPU == CPU`). This path materialises `[B, H, T, T]` `F32` scores per layer, which the encoder server budgets (section 7).

## 2. RoBERTa / XLM-RoBERTa (`BertArch::Roberta`)

- Absolute position embeddings start at `pos_id_offset = pad_token_id + 1` (default `pad_token_id = 1`, so positions `2 .. 2 + T`).
- Sequences with `T + pos_id_offset > max_position_embeddings` fail closed with `Error::InvalidArgument`.

## 3. ModernBERT, Jina-BERT v2, NeoBERT, EuroBERT

- **ModernBERT (`BertArch::ModernBert`):** Pre-LayerNorm with zero bias (`norm_bias = false`), layer 0 skips `attn_norm` (identity after `embeddings.norm`), `final_norm` after the last layer. Layer `i` uses global attention (`AttnMask::None`, `global_rope_theta`) iff `i % global_attn_every_n_layers == 0`, otherwise local bidirectional SWA (`half_window = local_attention / 2`, `local_rope_theta`). FFN is `GeGlu` (`Wi` `[2*I, D]`, `gate_first = true`: `gelu_erf(first_half) * second_half`).
- **Jina-BERT v2 (`BertArch::JinaBertV2`):** Post-LayerNorm, symmetric bidirectional ALiBi bias `bias[0, h, i, j] = (-m_h) * |i - j|` (built on the device from the `H` slopes and a `[T, T]` distance table) with standard Press et al. slopes `m_h` (`2^(-8/n * i)` for largest power-of-two `n <= H`, interleaved extra slopes `2^(-4/n * (2k+1))`), and `GeGlu` (`gated_layers` `[2*I, D]`, `gate_first = true`: `gelu(first_half) * second_half`, as `JinaBertGLUMLP`). GGUF (`jina-bert-v2`): `ffn_up` holds the fused `gated_layers`; files that split it carry `ffn_gate` (first half) + `ffn_up` (second half), fused back in that order. GGUF activations use the `tanh` GELU, as every GGUF encoder here.
- **NeoBERT (`BertArch::NeoBert`):** Pre-RMSNorm (`Prim::RmsNorm`), `final_norm` (`layer_norm`), bidirectional `AttnMask::None`. The fused `qkv` `[3 * D, D]` is split per head as the model code does (`qkv(x).view(B, T, H, 3 * hd).chunk(3, -1)`: rows `[H, 3, hd]`), RoPE rotates adjacent pairs (`view_as_complex` on `reshape(.., -1, 2)`, `rope_interleaved = true`), and the FFN is xformers SwiGLU: `w12` = `[w1; w2]` (or `w1`, `w2` apart), `silu(w1 x) * (w2 x)`, `w3` out. Checkpoints saved from `NeoBERTLMHead` (`model.` prefix, `decoder.*` head) load too. SafeTensors only.
- **EuroBERT (`BertArch::EuroBert`):** Pre-RMSNorm, NeoX (`rotate_half`) RoPE with GQA, SwiGLU FFN (`gate_proj` / `up_proj` / `down_proj`), `final_norm`, bidirectional `AttnMask::None`.
- **`nomic-bert`:** a gated SiLU MLP (`fc12` gate, `fc11` up); `activation_function` / `hidden_act` other than `swiglu`, `silu`, `gated-silu` is refused (`Error::Unsupported`).

## 4. EmbeddingGemma (`rustmlx::gemma_embed::GemmaEncoderModel`)

- Scaled input embeddings: `x = word_emb[tokens] * sqrt(hidden_size)`.
- Per-layer 4-norm sandwich (`input_layernorm`, `post_attention_layernorm`, `pre_feedforward_layernorm`, `post_feedforward_layernorm`) + per-head `q_norm`/`k_norm` before RoPE. HF SafeTensors adds `+1.0` to RMSNorm weights at load time; GGUF (`gemma-embedding`) already stores pre-shifted weights.
- 5:1 alternating attention: layer `i` is global (`AttnMask::None`, `rope_theta_global = 1_000_000`) iff `(i + 1) % 6 == 0`, else local bidirectional SWA with `half_window = sliding_window / 2` (`rope_theta_swa = 10_000`): HF's bidirectional Gemma 3 rewrites the window to `sliding_window // 2 + 1` and masks `|i - j| < 257` for `sliding_window = 512`, i.e. `|i - j| <= 256`; the GGUF reference's symmetric window is the same.
- GeGLU FFN (`gemma4::geglu` using `gelu_tanh_f32`), `output_norm`, `Mean` pooling, ordered SentenceTransformers `2_Dense` + `3_Dense` projection chain, optional Matryoshka truncation, and `F32` L2 normalisation (the shared `embed::l2_normalize_f32`, [FP_CONTRACT_EMBED_RERANK.md](FP_CONTRACT_EMBED_RERANK.md) §3). Defaults to `BF16` or `F32` activations.

## 5. T5 Encoder (`rustmlx::t5::T5EncoderModel`)

- Pre-norm T5 RMSNorm (`eps = 1e-6`), **no** absolute position embeddings, **unscaled** attention (`scale = 1.0`).
- Bidirectional relative position bucket mapping (`t5_relative_position_bucket`, `num_buckets = 32`, `max_distance = 128`, 16 negative + 16 positive buckets) gathered once from layer 0's `relative_attention_bias.weight` (`[num_buckets, H]`) into `[1, H, T, T]` `F32` and reused across all layers. GGUF `attn_rel_b` is `ne = {n_head, n_buckets}`, which reads as exactly that `[num_buckets, H]` layout; any other shape is refused (no transpose by shape, which is ambiguous when `H == num_buckets`, e.g. 32 / 32).
- FFN: `T5Ffn::Relu` (`max(wi(x), 0)`) or `T5Ffn::GeGlu` (`gelu_tanh(wi_0(x)) * wi_1(x)`).

## 6. Tokenizer Extensions

- **`RobertaProcessing`:** Wraps single sequences with `[cls_id, ..., sep_id]`.
- **`AddedToken` `lstrip` / `rstrip`:** Trims trailing whitespace before `lstrip` tokens and leading whitespace after `rstrip` tokens (required by RoBERTa `<mask>` and ModernBERT `[MASK]`).
- **SentencePiece Unigram (`tokenizer::unigram`):** Decodes HF `Precompiled` double-array trie `precompiled_charsmap`, applies `WhitespaceSplit` + `Metaspace` (spaces become `▁` first, then one `▁` is prepended only if the piece does not already start with one), and runs exact `f64` Viterbi DP (`UNK_PENALTY = 10.0`; the unknown candidate covers a character whenever no single-character piece does, even if longer pieces start there; consecutive `unk_id` fusion, optional `<0xXX>` byte fallback).
- **GGUF `"t5"` vocabularies (`tokenizer::unigram_gguf`, T5 / XLM-R GGUFs):** the GGUF reference's UGM tokenizer: control / unknown / user-defined tokens split out first; each fragment normalised by the `tokenizer.ggml.precompiled_charsmap` with `add_space_prefix` (default off) and `remove_extra_whitespaces`; Viterbi over normal, user-defined (score `0`) and unused tokens with the unknown score `min(normal scores) - 10`. No BOS by default, EOS (`1`) appended unless `add_eos_token = false`.

## 7. Encoder HTTP server bounds (`serve::encoder`)

- Connections queue (at most `4 x workers`) for a fixed pool of HTTP workers (`4 x --slots`, 8 to 32); beyond the queue a connection gets `503 server_busy`. One model thread runs every forward.
- Per request: at most 2048 inputs and 300,000 tokens (`413 request_too_large`). Each forward may materialise at most 8 GiB of attention scores (`2B + 1` `F32` `[H, T, T]` tensors on the unfused path: Jina-v2 and T5 always, the others for ragged batches); a request over it runs as contiguous micro-batches, and an input that cannot fit alone is refused with `413`. `serve_encoder_with_limits` takes other bounds (`EncoderLimits`).
- Decoder-only options are refused at startup rather than ignored: `--lora`, `--mtp`, `--slot-save-path`, `--cache-disk`, `--context-shift`, KV-cache options, and in the CLI `--draft-model`, `--control-vector`, `--f32-residual`, `--attn flash`.

## 8. Evidence

- `crates/rustmlx/tests/encoders.rs` (`0`-ULP `GPU == CPU` across all families, ragged-batch equivalence, mutation checks, and HTTP `/v1/embeddings` server tests).
- `crates/rustmlx/tests/encoder_semantics/` (host `f64` references written from the model code: Jina-v2 GLU order + ALiBi, NeoBERT per-head `qkv` + interleaved RoPE + `w12` / `w1`, `w2`, `w3` SwiGLU; the EmbeddingGemma window edge; the `nomic_bert` activation gate; GGUF vs SafeTensors for T5 with `H == num_buckets` and Jina-v2 fused / split FFN; the flash attentions refusing `BidirectionalWindow`).
- `crates/rustmlx/tests/encoder_tokenizers.rs` (Metaspace prefixing, the Viterbi unknown candidate, GGUF `"t5"`) and `crates/rustmlx/tests/encoder_serve.rs` (option refusals, connection bound, input and attention budgets).
