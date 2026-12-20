# Causal Embeddings and Reranking Contract (`rustmlx::embed`, `/v1/embeddings`, `/v1/rerank`)

This document pins the Tier T2 (`Device::Gpu == Device::Cpu`, 0-ULP) numerical definitions for causal decoder-based embedding readout (`Qwen3-Embedding-*` and compatible causal models) and causal binary-logit relevance reranking (`Qwen3-Reranker-*` and compatible causal models) exposed by `rustmlx::embed` and `rustmlx serve`.

All operations compose existing contracted Tier T2 primitives (`LlamaModel::hidden_states`, `LlamaModel::norm_hidden_for_logits`, `LlamaModel::forward`, `Array::try_astype(Dtype::F32)`, fixed-tree reductions `try_sum_axes` / `try_mean`, `try_maximum`, `try_rsqrt`, and owned `exp_f32` via `linear::sigmoid_f32`). No new Metal kernels are introduced.

---

## 1. Post-Norm Hidden Readout

Given a single non-empty token sequence `tokens` of length `T >= 1` (`1 <= T <= ctx_size`):

1. Compute the un-normed causal final-layer hidden states `H_raw` of shape `[T, D]` via `model.hidden_states(tokens)` (unrounded causal attention `AttnImpl::Exact` without a KV cache, identical on GPU and CPU).
2. Apply the model's final post-stack normalisation `H = model.norm_hidden_for_logits(&H_raw)` (`[T, D]` in the model's activation dtype; identity on Qwen4 where `output_hc` already produces post-norm states). Do **not** evaluate `lm_head`.

---

## 2. Pooling Modes (`EmbedPooling`)

Let `H_32 = f32(H)` (`Array::try_astype(Dtype::F32)`) of shape `[T, D]`:

- **`EmbedPooling::Last` (default — `Qwen3-Embedding` EOS / last-token causal readout):**
  $$p = H_{32}[T - 1, :] \in \mathbb{R}^D$$
  (In practice, `norm_hidden_for_logits` is applied only to `H_raw[T - 1 .. T, :]` because `RmsNorm` is row-independent, producing identical bits while skipping `T - 1` norm rows.)
- **`EmbedPooling::Mean` (`pooling_type: "mean"`):**
  $$p = \operatorname{mean}_{\text{axis}=0}(H_{32}) \in \mathbb{R}^D$$
  `Array::try_mean(0)` reduces axis 0 (`T`) using the contracted fixed 256-thread tree over `t = 0 .. T - 1` divided once by `RNE_f32(T)` (`docs/FP_CONTRACT.md` §"Reductions").
- **`EmbedPooling::None` (`pooling_type: "none"`):** refuses `/v1/embeddings` single-vector serialization unless requested via per-token API; HTTP `/v1/embeddings` supports `"last"` (default) and `"mean"`, failing closed (`400 invalid_request_error`) on unknown `pooling_type` values.

---

## 3. Matryoshka Dimension Truncation (`dimensions`) and L2 Normalisation

1. **Matryoshka Slice (before L2 normalisation, matching `Qwen3-Embedding` and OpenAI `dimensions`):**
   - If `dimensions: Some(d_out)` is specified, require `1 <= d_out <= D` (failing closed with `Error::InvalidArgument` / HTTP `400` if `d_out == 0` or `d_out > D`).
   - Slice $v = p[0 .. d_{\text{out}}]$. Otherwise $v = p$ ($d_{\text{out}} = D$).
2. **Optional L2 Normalisation (`normalize = true` by default):** the one shared helper `embed::l2_normalize_f32` (also `bert::l2_normalize_f32`), used by every embedding path (causal, BERT and the other encoders), so the same vector gives the same bits everywhere. It is the HF reference `torch.nn.functional.normalize(v, p=2, dim=-1)` (what sentence-transformers' `Normalize` and the `Qwen3-Embedding` reference code call):
   - Compute squared elements $s_i = \operatorname{mul}(v_i, v_i)$ in `f32`.
   - Reduce via the contracted fixed-tree sum $S = \operatorname{tree\_sum}(s)$ (`try_sum_axes(&[-1], true)`).
   - Norm $n = \max(\operatorname{sqrt}(S), \varepsilon)$ with $\varepsilon = 10^{-12}\text{f32}$ (`embed::L2_NORM_EPS`, `F.normalize`'s default) via `try_sqrt` and `try_maximum`, so an all-zero vector yields exact `+0.0` rather than `NaN`.
   - Divide $u_i = \operatorname{div}(v_i, n)$ via `BinaryOp::Div`.
   - **Spec change (bit-changing):** this path used $u_i = \operatorname{mul}(v_i, \operatorname{rsqrt}(\max(S, 10^{-24})))$ until the formulas were unified on `F.normalize`; causal embedding outputs can differ from earlier releases in the last bits (`GPU == CPU` stays 0-ULP).
   - When `normalize = false`, output $u = v$ directly in `f32`.

---

## 4. Wire Encoding (`encoding_format`)

- **`"float"` (default):** Each `f32` element of $u$ is formatted as a finite JSON number (non-finite values fail closed with HTTP `500`).
- **`"base64"`:** The `4 * d_out` IEEE-754 little-endian bytes (`f32::to_le_bytes()`) of $u$ are RFC 4648 standard-alphabet Base64-encoded (`A-Z`, `a-z`, `0-9`, `+`, `/`, `=` padding).
- Any other `encoding_format` is refused with HTTP `400 invalid_request_error`.

---

## 5. Causal Reranking (`rustmlx::embed::rerank`, `POST /v1/rerank`)

Given a `query` string, `documents: [doc_0, ..., doc_{N-1}]`, optional `instruction` (defaulting to the official Qwen3-Reranker instruction `"Given a web search query, retrieve relevant passages that answer the query"`), and `(yes_id, no_id)` resolved from the loaded `Tokenizer` (`token_to_id("yes")` vs `token_to_id("no")`, falling back to `"Yes"` / `"No"` if lowercase is absent, and failing closed if neither pair exists or `yes_id == no_id`):

1. **Prompt Construction (`Qwen3-Reranker` ChatML template when `<|im_start|>` is present, else raw `<Instruct>/<Query>/<Document>` fallback):**
   - Shared prefix (encoded once per request and reused across all `N` documents via `KvCache` prefix snapshot / truncation!):
     ```text
     <|im_start|>system
     Judge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>
     <|im_start|>user
     <Instruct>: {instruction}
     <Query>: {query}
     <Document>: 
     ```
   - Per-document suffix for `doc_i`:
     ```text
     {doc_i}<|im_end|>
     <|im_start|>assistant
     <think>

     </think>

     ```
     (When `<think>` is absent in `Tokenizer`, `<|im_start|>assistant\n` is used without `<think>` tags.)
2. **Binary Yes/No Relevance Score (`f32`, 0-ULP GPU == CPU):**
   - Evaluate the next-token logits `L` (`[1, V]`) at the final token of the formatted `(query, doc_i)` prompt, widened to `f32`:
     $$l_{\text{yes}} = \text{f32}(L[0, \text{yes\_id}]), \qquad l_{\text{no}} = \text{f32}(L[0, \text{no\_id}])$$
   - Compute the two-class softmax probability of `"yes"` over `{"yes", "no"}` via the contracted `f32` logistic sigmoid (`crate::linear::sigmoid_f32` = `1 / (1 + exp_f32(-(l_yes - l_no)))`):
     $$\text{score}_i = \sigma_{\text{f32}}(\operatorname{sub}(l_{\text{yes}}, l_{\text{no}})) \in [0, 1]$$
     Note: algebraically $\frac{e^{l_{\text{yes}}}}{e^{l_{\text{yes}}} + e^{l_{\text{no}}}} = \frac{1}{1 + e^{-(l_{\text{yes}} - l_{\text{no}})}}$; pinning the single margin `sigmoid_f32(sub(l_yes, l_no))` avoids overflow for large logits without requiring a 2-element max-reduction node.
3. **Deterministic Sorting (`top_n`):**
   - Results `(index, relevance_score)` are sorted in **descending** `relevance_score` order using flushed `f32` total ordering (`-0.0 == +0.0`), with **ties broken by ascending original document `index`**, then truncated to `top_n` (`1 <= top_n <= N`, default `N`).
