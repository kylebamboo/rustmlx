# Grammar-Constrained Logit Masking and Forced-Token Fast-Forward Contract (`rustmlx::grammar`)

This document pins the Tier T2 (`Device::Gpu == Device::Cpu`, 0-ULP) numerical and deterministic state-machine contract for Pushdown-Automaton (PDA) structured output decoding (`grammar` GBNF, OpenAI `response_format` `json_object` / `json_schema`, and `strict: true` tool-call argument schemas) and Rank 8 forced-token batched fast-forward.

---

## 1. Sign- and NaN-Preserving Token Masking (`Array::try_where`)

Let $L \in \mathbb{R}^{1 \times V}$ (or $[V]$) be the model's unmasked next-token logits widened to `f32` (`L_32 = L.try_astype(Dtype::F32)`), and let $A \subseteq \{0, \dots, V - 1\}$ be the set of token IDs currently accepted by the active grammar PDA state.

1. **Fail-Closed Dead-End Rule:**
   - If $A = \emptyset$ (`allowed_count == 0`), decoding **must** fail closed immediately with `Error::InvalidArgument` (HTTP `400` or `500`), never silently falling back to unmasked logits.
2. **Exact Bitmask Application (`try_where`, never additive `+ (-inf)`):**
   - Construct the boolean keep mask $M \in \{0, 1\}^{1 \times V}$ (`Dtype::U32`, where `M[0, v] = 1` iff $v \in A$ and `0` otherwise) and the scalar negative-infinity constant $N_{-\infty} = -\infty_{\text{f32}}$ (`f32::NEG_INFINITY`).
   - Compute the masked logits via:
     $$\tilde{L}_{32} = \operatorname{where}(M, L_{32}, N_{-\infty})$$
     (`Array::try_where(&keep_u32, &logits_f32, &neg_inf)`).
   - **Why `try_where` is required by contract:** Additive masking (`logits + mask_0_or_neg_inf`) mutates `-0.0 + 0.0 -> +0.0` under IEEE-754 addition and turns `+inf + (-inf)` into `NaN` (which `argmax` / `sample_chain` would propagate instead of rejecting). `try_where` copies the exact 32-bit pattern of every allowed logit untouched and writes canonical `-inf` (`0xff800000`) to every disallowed token on both GPU and CPU.

---

## 2. Sampler Chain Ordering and Coupled RNG Invariance

When grammar masking is active on decode step $s$:

1. **Pre-Sampler Application:** Grammar masking applies **before** `random::sample_chain` (`docs/FP_CONTRACT_SAMPLING_EXT.md`) so repetition/DRY penalties, temperature scaling, Mirostat v2, `top_k`, `top_p`, `min_p`, `typical_p`, `top_n_sigma`, and XTC operate strictly over grammar-legal tokens ($L_v = -\infty$ tokens have zero softmax mass and are excluded from candidate pools).
2. **Philox Step Counter Invariance:** Decode step $s$ (`0`-indexed completion token index) derives its RNG key as `Key::new(seed).fold_in(s as u32)`, identical on GPU and CPU.

---

## 3. Lazy Activation Across Thought Channels and Trigger Prefixes

Reasoning models emit free-form chain-of-thought tokens inside a model-specific thought channel before emitting the structured JSON answer or tool call:

- `ThoughtProtocol::XmlThink`: inside `<think>...</think>` (until `</think>` closes and optional post-close newlines are consumed).
- `ThoughtProtocol::MuseAtem`: inside `assistant to=self<|message|>...<|eot|>` until `assistant to=user<|message|>` begins.
- `ThoughtProtocol::GemmaChannel`: inside `<|channel>thought\n...<channel|>` until `<channel|>` closes.
- `ThoughtProtocol::Inkling2`: inside `<|message_thought|>...<|end_message|>` until `<|message_model|>` begins.

**Contract Rule:**
- While the stream decoder is inside an active thought channel (or waiting for an explicit trigger prefix such as `<tool_call>`), the grammar PDA remains **dormant** (no logit mask is applied and no PDA transitions occur).
- The instant the thought channel closes into the answer channel (or the trigger prefix completes), the grammar PDA transitions to `Active` and masks every subsequent answer token until the root nonterminal reaches an accepting end state (at which point only EOS / stop tokens — or trailing optional whitespace followed by EOS — are allowed).

---

## 4. Vocabulary Byte Mapping and Fail-Closed JSON Schema / GBNF Subset

1. **Token Byte Mapping:**
   - Every non-special token ID $v \in [0, V)$ maps to its exact decoded byte sequence `tok.decode_bytes(&[v], true)`, while in-band tool delimiter special tokens (`grammar::vocab_trie::IN_BAND_TOOL_TOKENS`: `<tool_call>`, `<|python_tag|>`, Mistral `[TOOL_CALLS]`/`[ARGS]`, Gemma 4 `<|tool_call>`/`<|"|>`, DeepSeek `<｜tool▁call▁begin｜>`, GLM `<arg_key>`, ...) are included via `tok.decode_bytes(&[v], false)` (excluding EOS/control/thought special tokens in `stop_ids` or `<think>`/`</think>`, which are gated separately by PDA accept state and `ThoughtProtocol` channel state).
   - Multi-byte UTF-8 sequences split across BPE tokens advance the byte-level PDA byte-by-byte, permitting partial UTF-8 lead/continuation bytes iff at least one valid completion exists in the PDA language.
2. **Supported GBNF & JSON Schema Subset (Fail-Closed):**
   - **GBNF (`grammar`):** Rules `name ::= alt ("|" alt)*`, character classes `[a-z]`, ASCII negated classes `[^"\\]`, quoted literals `"..."`, grouping `(...)` (`MAX_PARSE_DEPTH = 64`), repetition `*`, `+`, `?`, `{m,n}` (`n <= 64`), and `root` start rule (`MAX_DEPTH = 64`, `MAX_PDA_OPS = 65536`, `MAX_ACTIVE_STACKS = 512`). Malformed syntax, negated non-ASCII classes, or undefined rule references return HTTP `400 invalid_request_error`.
   - **JSON Schema (`response_format: {"type": "json_schema", ...}` and `strict: true` tools):**
     - Supported keywords: `type` (`"object"`, `"array"`, `"string"`, `"number"`, `"integer"`, `"boolean"`, `"null"`, or array union of primitives), `properties`, `required`, `additionalProperties` (`false`, `true`, or schema), `items`, `prefixItems` (with `"items": false`), `minItems`, `maxItems`, `enum`, `const`, `anyOf` / `oneOf` (up to 16 branches), `$defs` / `definitions` + local `$ref` (`"#/$defs/..."` / `"#/definitions/..."`, acyclic), `description` / `title` / `$schema` (annotation-only).
     - Bounded inter-token JSON whitespace (`<= 4` consecutive whitespace bytes between structural tokens) prevents infinite whitespace degeneration.
     - **Fail-Closed Refusal:** Any unsupported validation keyword that would silently weaken schema enforcement (`pattern`, `format`, `allOf`, `not`, `if`/`then`/`else`, `patternProperties`, `minLength`/`maxLength`, `minimum`/`maximum`/`exclusiveMinimum`/`exclusiveMaximum`, `multipleOf`, `uniqueItems`, `minProperties`/`maxProperties`, external `$ref`) is **refused upfront** with `Error::Unsupported` / HTTP `400 invalid_request_error` naming the exact keyword.

---

## 5. Forced-Token Batched Fast-Forward (`Rank 8`, 0-ULP Bit-Identical)

Whenever the grammar PDA is `Active` at decode position $p$ and `allowed_tokens` contains **exactly one** token ID $t_0$ (`A = {t_0}`):

1. For finite model logits (`logits[t_0]` finite), every valid sampler (`temperature == 0` greedy or `temperature > 0` stochastic with `min_keep <= 1` over 1 finite logit and $V - 1$ `-inf` logits) deterministically selects $t_0$ with probability $1$, regardless of the model's logit values at position $p$ (when `params.mirostat == 2`, $\mu$ updates from the target token's surprise $-\log_2 p(t_0) = 0$ after masking, i.e., $\mu \leftarrow \mu - \eta (0 - \tau) = \mu + \eta \tau$, also independent of finite unmasked logits).
2. Advancing the PDA on $t_0$ may yield another singleton $A_1 = \{t_1\}$, forming a deterministic forced chain $[t_0, t_1, \dots, t_{k-1}]$ of length $1 \le k \le K_{\text{ff}}$ (capped at $K_{\text{ff}} = 32$ and remaining `max_new` / stop-string bounds).
3. Evaluating `[sampled_prev, t_0, ..., t_{k-1}]` in **one** batched `model.forward(&batch_tokens, &mut cache, true)` call (while recording `sampler.accept(t_j)` and streaming each token through `TokenStreamDecoder`) updates the KV / recurrent states and produces the post-$t_{k-1}$ logits with **0-ULP identical bits** to $k$ sequential single-token `model.forward` calls (guaranteed by causal masking + Tier T2 `M`-invariant single-chain `matmul` / `seg_dot` / `GatedDeltaRule` / `QsaAttention` definitions).
