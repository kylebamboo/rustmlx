# Floating-Point Contract: Native Importance Matrix Collection (`rustmlx imatrix`)

Companion to [FP_CONTRACT.md](FP_CONTRACT.md) and [QUANTIZE.md](QUANTIZE.md). Defines the numerical
contract for `rustmlx::imatrix::collect` (`rustmlx imatrix`), which collects per-column squared
input activations $\sum x_c^2$ and per-matrix token counts over a calibration corpus and writes
GGUF or legacy `.dat` importance matrices consumed by `rustmlx quantize --imatrix` and
`llama-quantize --imatrix`.

---

## 1. Zero Normal-Forward Overhead & Exact Mode

1. **Isolated collection path.** Collection runs in `crate::imatrix::collect` without adding any
   branch, callback, or thread-local check to `Linear::forward`, `LlamaModel::forward`, or
   `LlamaModel::hidden_states`.
2. **Exact base forward.** Every calibration chunk runs an uncached single-sequence (`B = 1`)
   forward from position `0` with:
   - `AttnImpl::Exact` (exact causal attention; `Llama4` chunked iRoPE uses `attend_disjoint_chunks`
     when `chunk_size > attn_chunk_size`, identical to `LlamaModel::hidden_states`),
   - `MatmulImpl::Exact` (contract T2 exact matmul, regardless of `model.matmul_impl`),
   - no residual steering (`model.steer.is_some()` is refused with `Error::Unsupported`),
   - any attached `model.adapter` applied identically to `LlamaModel::hidden_states` (so an
     adapter-adapted model can be calibrated directly if desired),
   - Qwen4 multi-stream hyper-connection models (`model.qwen4.is_some()`) refused fail-closed with
     `Error::Unsupported` naming Qwen4 multi-stream HC. Inkling 2 looped MoE and Muse-Glimmer GGUF
     models are refused likewise.
   - Gemma 4 (`gemma4` GGUF) runs `imatrix::collect::gemma4`. It is `gemma4::forward_hidden_tapped`
     without a cache, with the statistics below recorded: sqrt(D) embedding scale, SWA and global
     `k_eq_v` layers, sandwich norms, the parallel dense GeGLU and routed MoE branches, and
     `layer_output_scale`. Its residual stream is the model's own. Each layer's recorded `attn_q`
     input and the output projection's input are bit-identical to `hidden_states_at`'s residuals,
     normed (`tests/gemma4/imatrix.rs`).

---

## 2. Tokenisation & Chunking

1. **Tokenisation.**
   - Default (`parse_special = false` on GGUF tokenizers via `encode_with(text, add_special, false)`;
     `encode(text, add_special)` on Hugging Face `tokenizer.json`, where `add_special` defaults to
     `true`, matching `llama-imatrix`'s `common_tokenize(ctx, text, add_special = true, parse_special = false)`
     rule on GGUF and `AutoTokenizer` BOS rules on HF directories).
   - If a GGUF tokenizer has `adds_bos() == Some(bos)` and `add_special` is enabled, `bos` is
     prepended once to the token stream when `encode_with(..., false, false)` is used (or handled by
     `encode_with(text, add_special, false)` directly).
2. **Contiguous chunks.**
   - `chunk_size >= 1` (default `512`).
   - Given `N` calibration tokens, `n_full = N / chunk_size` full chunks `[k * chunk_size .. (k + 1) * chunk_size]`
     are formed (`0 <= k < n_full`, capped by `max_chunks` when `Some(max)` is given).
   - Trailing partial tokens (`N % chunk_size < chunk_size`) are dropped, matching `llama-imatrix`
     (`n_chunks = tokens.size() / n_ctx`). If `N < chunk_size`, collection fails closed with
     `Error::InvalidArgument` naming the token count and `chunk_size`.

---

## 3. Per-Chunk Statistics & Cross-Chunk Accumulation (`GPU == CPU` 0 ULP)

For each chunk $k \in \{0, \dots, C - 1\}$ of $T = \text{chunk\_size}$ tokens:

### 3.1 Dense 2-D Projections (`n_mat = 1`, input `x` of shape `[T, K]`)

1. Widen `x` to `F32` (exact for `F16`, `BF16`, `F32`): `xf = f32(x)` (`[T, K]`).
2. Elementwise square in `F32`: `x2 = mul(xf, xf)` (`[T, K]`, flushed per T2).
3. Reduce along axis `0` (`T` rows) via `x2.try_sum(0)` (`[K]` `F32`): transposes `[T, K] -> [K, T]`
   contiguous and reduces each column's `T` squared activations with the T2 fixed 256-lane
   reduction tree (`Prim::Reduce(ReduceOp::Sum)`).
4. Evaluate all per-layer chunk reduction arrays in one `crate::eval` batch on `model.device`.
5. Accumulate onto the host running vector `in_sum2[0..K]` (initialised to `+0.0f32`) in chunk order
   $k = 0, 1, \dots, C - 1$:
   $$\text{in\_sum2}[c] \leftarrow \text{reference::ops::add}(\text{in\_sum2}[c], s_{2,k}[c]), \quad \text{counts}[0] \leftarrow \text{counts}[0] + T.$$

### 3.2 Routed Sparse MoE 3-D Projections (`n_mat = E`, `idx` `U32 [T, top_k]`, input `x` `[T, top_k, K]`)

1. Flatten routed slots $M = T \cdot \text{top\_k}$ in row-major `(token, slot)` order:
   `idx_flat` (`U32 [M]`), `xf = f32(x_flat)` (`F32 [M, K]`), `x2 = mul(xf, xf)` (`F32 [M, K]`).
2. Per-expert sum of squares in `F32` via `Array::try_scatter_add_rows(&zeros([E, K], F32), &idx_flat, &x2)`
   (`F32 [E, K]`): for each expert $e \in \{0, \dots, E - 1\}$, sums all rows $m \in \{0, \dots, M - 1\}$
   with `idx_flat[m] == e` sequentially from `+0.0f32` in ascending $m$ order (`Prim::ScatterAddRows`,
   0-ULP `GPU == CPU`).
3. Per-expert routed token counts: count `idx_flat[m] == e` over $m \in \{0, \dots, M - 1\}$ into
   `chunk_counts[e]` (`i64`).
4. Cross-chunk host accumulation in chunk order $k = 0, \dots, C - 1$:
   for each $e \in \{0, \dots, E - 1\}$ and $c \in \{0, \dots, K - 1\}$,
   $$\text{in\_sum2}[e \cdot K + c] \leftarrow \text{reference::ops::add}(\text{in\_sum2}[e \cdot K + c], s_{2,k}[e \cdot K + c]), \quad \text{counts}[e] \leftarrow \text{counts}[e] + \text{chunk\_counts}[e].$$

Because every device op (`Cast`, `Binary(Mul)`, `Reduce(Sum)`, `ScatterAddRows`, and the forward
primitives) is T2 `GPU == CPU` 0-ULP bit-exact and cross-chunk addition runs on the host via
`reference::ops::add` in deterministic chunk order, the resulting `Imatrix` (and its serialized GGUF
or legacy `.dat` bytes) is **0-ULP byte-for-byte identical between `--cpu` and Metal GPU**.

---

## 4. GGUF Tensor Naming & Qwen3.5 Value-Head Tiling

Entries are keyed by canonical llama.cpp GGUF weight names so `Imatrix::quant_weights()` matches
`quantize_gguf` (whether the imatrix was collected from an HF safetensors directory or a GGUF file):

- **Full-attention mixer (`blk.{i}.*`):**
  - `input_norm(x)` (`[T, D]`): `blk.{i}.attn_q.weight`, `blk.{i}.attn_k.weight`, `blk.{i}.attn_v.weight`.
  - post-attention (and post-`sigmoid(gate)` when `output_gate` is true) `o` (`[T, H * hd]`):
    `blk.{i}.attn_output.weight`.
- **Gated DeltaNet linear-attention mixer (`blk.{i}.*`, Qwen3.5 / Qwen3.5-MoE):**
  - `input_norm(x)` (`[T, D]`): emitted under both split and converter-stacked GGUF projection names
    (`blk.{i}.attn_qkv.weight`, `blk.{i}.attn_gate.weight`, `blk.{i}.attn_qkv_gate.weight`,
    `blk.{i}.ssm_beta.weight`, `blk.{i}.ssm_alpha.weight`, `blk.{i}.ssm_beta_alpha.weight`) so both
    older split and 1579b02 stacked GGUF files find their exact entry.
  - Gated RMSNorm output `g` (`[T, Hv * Dv]`) -> `blk.{i}.ssm_out.weight`:
    when `Hk < Hv`, GGUF stores `blk.{i}.ssm_out.weight`'s input columns in **tiled value-head order**
    (tiled slot `r * Hk + g_k` holds Hugging Face head `g_k * (Hv / Hk) + r`, `Dv` contiguous
    channels per head). `collect` always permutes `g` into tiled value-head order when `Hk < Hv`
    before computing `s2` (matching both HF safetensors converted via `hf_to_gguf` /
    `convert_hf_to_gguf.py` and GGUF models).
- **Dense FFN (`blk.{i}.*`):**
  - `post_attn_norm(x)` (`[T, D]`): `blk.{i}.ffn_gate.weight`, `blk.{i}.ffn_up.weight`.
  - `swiglu(gate, up)` (`[T, I]`): `blk.{i}.ffn_down.weight`.
- **Sparse MoE FFN (`blk.{i}.*`):**
  - Routed input `hb` (`[T, top_k, D]`, post-`sigmoid` weight scaling when `sigmoid_pre_input` is
    true on Llama 4): `blk.{i}.ffn_gate_exps.weight`, `blk.{i}.ffn_up_exps.weight` (`n_mat = E`).
  - Routed `swiglu(gate, up)` (`[T, top_k, I_moe]`): `blk.{i}.ffn_down_exps.weight` (`n_mat = E`).
  - Optional `SharedExpert`: `post_attn_norm(x)` (`[T, D]`) -> `blk.{i}.ffn_gate_shexp.weight`,
    `blk.{i}.ffn_up_shexp.weight`; `swiglu` (`[T, I_shared]`) -> `blk.{i}.ffn_down_shexp.weight`.
  - Unquantised routers (`ffn_gate_inp.weight`, `ffn_gate_inp_shexp.weight`) are omitted.
- **Gemma 4 (`blk.{i}.*`):** `input_norm(x)` -> `attn_q`, `attn_k`, and `attn_v` only on layers
  that have it (`k_eq_v` global layers do not). The attention output -> `attn_output`. The
  pre-FFN norm -> `ffn_gate`, `ffn_up`. `geglu(gate, up)` -> `ffn_down`. On MoE layers the routed
  `pre_ffw_norm_2(u)` (`[T, top_k, D]`) -> `ffn_gate_up_exps` (the fused GGUF tensor) and the split
  `ffn_gate_exps` / `ffn_up_exps`, and the routed expert GeGLU -> `ffn_down_exps` (`n_mat = E`).
  The F32 router `ffn_gate_inp` is omitted.
  - **Against `llama-imatrix` 1.2.0** (gemma-4-26B-A4B-it Q4_0, one chunk of 128 tokens, Metal).
    Every one of its 265 non-router entries is present with the same name, and the dense counts
    are equal. Layer 0's inputs agree to 1e-7 relative. The gap grows with depth to a median of
    ~4e-3 relative by layer 29 (cosine >= 0.9998 on dense entries): two implementations with
    different rounding through 30 quantised layers. Expert routing is identical for layers 0-8;
    over all layers 77 of 30,720 token-expert assignments (0.25%) differ, near-ties flipped by that
    drift. Expert entries with few tokens therefore differ by more.
- **Known difference from `llama-imatrix` (all architectures).** `llama-imatrix` overwrites the
  first token of **every** chunk with BOS when the vocabulary adds one. We prepend BOS once to
  the token stream, so chunks after the first see their real first token.
- **Optional `--process-output`:**
  - `norm_hidden_for_logits(x)` (`[T, D]`): `output.weight` (when `lm_head.is_some()`, or
    `token_embd.weight` when tied and `process_output` is requested — `output.weight` is emitted
    whenever `process_output` is true on untied models; on tied models `output.weight` is absent in
    GGUF, and `llama-quantize` uses `token_embd.weight` only when sizes match `[D]`, which differs
    from `token_embd.weight`'s `ne0 = D`! Specifically, in GGUF `token_embd.weight` has `dims = [D, V]`
    so `ne0 = D`! When tied and `process_output` is true, emitting `token_embd.weight` with `[D]`
    matches `ne0 = D`!). To match `llama-imatrix --process-output`, `output.weight` is recorded when
    `model.lm_head.is_some()`, and `token_embd.weight` when `model.lm_head.is_none()`.
