# Floating-Point Contract: Muse-Glimmer (`muse-glimmer`)

This companion contract specifies the exact floating-point and schedule semantics of the
**Muse-Glimmer** text decoder (`general.architecture = "muse-glimmer"`, e.g. `Muse-Glimmer-30B` and `Muse-Glimmer-1.5-30B`)
for inference and LoRA / QLoRA fine-tuning. All arithmetic inherits the Tier-2 (`Device::Gpu ==
Device::Cpu`, 0-ULP) rules in [FP_CONTRACT.md](FP_CONTRACT.md) and the owned `tanh_f32` /
`softcap_f32` definitions in [FP_CONTRACT_INKLING2.md](FP_CONTRACT_INKLING2.md); no new Metal
shaders or Metal math-library transcendentals are introduced.

---

## 1. Architecture & Schedule Overview

Let $D$ be `embedding_length` (`6656`), $F$ be `feed_forward_length` (`19968`), $L$ be
`block_count` (`52`), $H$ be `attention.head_count` (`32`), $H_{kv}$ be `attention.head_count_kv`
(`2`), $d_h$ be `attention.key_length == attention.value_length` (`128`), and $V$ be `vocab_size`
(`202048`). Let $\mathrm{dt} \in \{\text{F32}, \text{BF16}, \text{F16}\}$ be the model activation
dtype (`F32` when `token_embd.weight` is block-quantised or `--f32-residual` is active, otherwise
the embedding float dtype), and $R_{\mathrm{dt}}$ round-to-nearest-even into $\mathrm{dt}$.

### 1.1 Per-layer Sliding-Window + RoPE / NoPE Schedule (`is_swa`)

1. `{arch}.attention.sliding_window` gives window width $W \ge 1$ (`2048` on `Muse-Glimmer-30B`).
2. `{arch}.attention.sliding_window_pattern` resolves per-layer boolean flags
   $\mathrm{is\_swa}[i]$ for $i \in [0, L)$:
   - If stored as a GGUF boolean array, its length must equal $L$ and supplies
     $\mathrm{is\_swa}[i]$ directly (`[true, true, true, false, ...]` on `Muse-Glimmer-30B`).
   - If stored as a positive integer period $P$ (or omitted, defaulting to $P = 4$),
     $\mathrm{is\_swa}[i] = ((i \bmod P) < P - 1)$ (`P = 0` sets all layers to `false`).
3. **Coupled RoPE / NoPE rule** (`rope_pattern == is_swa`):
   - **SWA layers** ($\mathrm{is\_swa}[i] = \text{true}$): apply **interleaved (normal) RoPE**
     (`traditional = true`, consecutive feature pairs $(x_{2m}, x_{2m+1})$ for
     $m \in [0, d_h / 2)$) with base $\theta_{\mathrm{swa}}$ (`{arch}.rope.freq_base_swa` if
     present, else `{arch}.rope.freq_base`, `500000.0` on `Muse-Glimmer-30B`), and causal
     sliding-window attention mask `AttnMask::Causal { offset, window: W }` where key $j$ is
     visible to query position $p = \mathrm{offset} + r$ iff $j \le p$ and $p - j < W$.
   - **Global layers** ($\mathrm{is\_swa}[i] = \text{false}$): apply **NoPE** (no rotary position
     embedding) and full causal attention `AttnMask::Causal { offset, window: 0 }` ($j \le p$).

---

## 2. Exact Forward Equations

### 2.1 Post-Embedding Parameterless RMSNorm

Token embeddings $E = \mathrm{embed}(\text{tokens}) \in \mathrm{dt}^{[B, T, D]}$ are normalised
immediately after lookup with unit scale $\mathbf{1}_D \in \mathrm{dt}^D$ and
$\varepsilon_{\mathrm{pre}} = \text{f32}(\text{layer\_norm\_rms\_epsilon})$ (`1e-5`):

$$x^{(0)} = \mathrm{rms\_norm}(E, \mathbf{1}_D, \varepsilon_{\mathrm{pre}})$$

using the contracted tree-sum `Prim::RmsNorm` (`FP_CONTRACT.md`).

### 2.2 Decoder Block $i \in [0, L)$: 4-Norm Sandwich & Gated Attention

Muse-Glimmer uses two distinct RMSNorm epsilons per block:
- Pre-norm & QK-norm epsilon: $\varepsilon_{\mathrm{pre}} = \text{layer\_norm\_rms\_epsilon}$
  (`1e-5`; `weight + 1` and `qk_scale_factor` are folded into the stored 1-D `F32` GGUF norm
  tensors at conversion time, and 1-D `F32` norm weights retain `F32` precision via
  `RmsNorm::forward`).
- Post-attention & post-FFN norm epsilon: $\varepsilon_{\mathrm{post}} = 10^{-8}$ (`1e-8_f32`).

Given block input $x^{(i)} \in \mathrm{dt}^{[B, T, D]}$:

1. **Pre-attention norm**:
   $$h = \mathrm{rms\_norm}(x^{(i)}, w_{\mathrm{attn\_norm}, i}, \varepsilon_{\mathrm{pre}})$$
2. **Q/K/V projections & QK-norm**:
   $$(q_0, k_0, v_0) = \bigl(\mathcal{L}_Q(h),\, \mathcal{L}_K(h),\, \mathcal{L}_V(h)\bigr)$$
   Reshape $q_0 \to [B, T, H, d_h]$ and $k_0, v_0 \to [B, T, H_{kv}, d_h]$, apply per-head
   RMSNorm before RoPE:
   $$q_1 = \mathrm{rms\_norm}(q_0, w_{q\_\mathrm{norm}, i}, \varepsilon_{\mathrm{pre}}), \qquad
     k_1 = \mathrm{rms\_norm}(k_0, w_{k\_\mathrm{norm}, i}, \varepsilon_{\mathrm{pre}})$$
   and transpose $q_1, k_1, v_0$ to $[B, H_{(kv)}, T, d_h]$.
3. **Conditional interleaved RoPE**:
   If $\mathrm{is\_swa}[i]$, apply `Prim::Rope { traditional: true }` over all $d_h$ features of
   $q_1$ and $k_1$; otherwise leave $q_1, k_1$ unrotated.
4. **Scaled dot-product attention**:
   With $s = 1 / \sqrt{d_h}$ (`f32`) and $w_i = W$ if $\mathrm{is\_swa}[i]$ else $0$, evaluate
   contracted GQA attention (`AttnMask::Causal { offset, window: w_i }`), then transpose and
   reshape the output back to $a \in \mathrm{dt}^{[B, T, H \cdot d_h]}$.
   - During training (`cache == None`), `AttnImpl::Exact` is always used so forward and
     `unfused_attention` VJP differentiate identically through `window: w_i`.
   - With a `KvCache`, user-configured `--kv-window` or `--kv-quant` overrides on a model with
     per-layer SWA ($W > 0$) are refused fail-closed (`Error::Unsupported`) so intrinsic SWA and
     global layers cannot have their visibility silently altered.
5. **Pre-`o_proj` sigmoid attention gate** (from pre-attention normed input $h$):
   $$g_{\mathrm{raw}} = \mathcal{L}_{\mathrm{AttnGate}}(h) \in \mathrm{dt}^{[B, T, H \cdot d_h]}$$
   $$g = R_{\mathrm{dt}}\!\left(\frac{1}{1 + \exp_{\mathrm{f32}}(-\text{f32}(g_{\mathrm{raw}}))}\right)$$
   $$a_{\mathrm{gated}} = R_{\mathrm{dt}}(a \cdot g)$$
6. **Output projection, post-attention norm ($\varepsilon_{\mathrm{post}} = 10^{-8}$), and residual**:
   $$y_o = \mathcal{L}_O(a_{\mathrm{gated}})$$
   $$u = R_{\mathrm{dt}}\!\left(x^{(i)} + \mathrm{rms\_norm}(y_o, w_{\mathrm{post\_attn\_norm}, i}, \varepsilon_{\mathrm{post}})\right)$$
7. **Pre-FFN norm ($\varepsilon_{\mathrm{pre}}$), SwiGLU FFN, post-FFN norm ($\varepsilon_{\mathrm{post}} = 10^{-8}$), and residual**:
   $$h_f = \mathrm{rms\_norm}(u, w_{\mathrm{ffn\_norm}, i}, \varepsilon_{\mathrm{pre}})$$
   $$y_f = \mathcal{L}_{\mathrm{Down}}\!\left(\mathrm{swiglu}\bigl(\mathcal{L}_{\mathrm{Gate}}(h_f),\, \mathcal{L}_{\mathrm{Up}}(h_f)\bigr)\right)$$
   $$x^{(i+1)} = R_{\mathrm{dt}}\!\left(u + \mathrm{rms\_norm}(y_f, w_{\mathrm{post\_ffw\_norm}, i}, \varepsilon_{\mathrm{post}})\right)$$

### 2.3 Output Head, Logit Scale, and `tanh` Softcap

After layer $L - 1$:

1. Final norm: $h_{\mathrm{out}} = \mathrm{rms\_norm}(x^{(L)}, w_{\mathrm{output\_norm}}, \varepsilon_{\mathrm{pre}})$.
2. Vocabulary projection: $z_0 = \mathcal{L}_{\mathrm{head}}(h_{\mathrm{out}}) \in \mathrm{dt}^{[N, V]}$.
3. In `f32`, apply `{arch}.logit_scale` ($\alpha_{\mathrm{logit}}$, `0.1961161345` on
   `Muse-Glimmer-30B`; `1.0` when omitted) followed by `{arch}.final_logit_softcapping` ($C > 0$,
   `20.0` on `Muse-Glimmer-30B`) via owned `softcap_f32` ([FP_CONTRACT_INKLING2.md](FP_CONTRACT_INKLING2.md) §1):
   $$z_1 = \text{f32}(z_0) \cdot \alpha_{\mathrm{logit}}$$
   $$z_2 = \begin{cases}
     C \cdot \mathrm{tanh\_f32}\!\bigl(z_1 \cdot (1 / C)\bigr) & \text{if } C > 0 \\
     z_1 & \text{if } C = 0
   \end{cases}$$
   $$\mathrm{logits} = R_{\mathrm{dt}}(z_2)$$

---

## 3. Native LoRA & QLoRA Contract

1. **Adaptable projections**: Every block linear projection $\mathcal{L}_m$ participates in the
   existing bit-exact LoRA / QLoRA formulation ([FP_CONTRACT.md](FP_CONTRACT.md) "LoRA"):
   - `self_attn.{q,k,v,o}_proj` (`Module::{Q, K, V, O}`)
   - `self_attn.gate_proj` (`Module::AttnGate`, index `15`, appended after existing modules so
     indices `0..15` and Philox initialisation keys of all prior architectures remain unchanged;
     PEFT path `base_model.model.model.language_model.layers.{i}.self_attn.gate_proj`)
   - `mlp.{gate,up,down}_proj` (`Module::{Gate, Up, Down}`)
2. **Differentiable scaled + softcapped cross-entropy**:
   Both unchunked and checkpointed chunked training loss (`target_nlls`,
   [FP_CONTRACT_CHUNKED_LOSS.md](FP_CONTRACT_CHUNKED_LOSS.md)) apply the exact §2.3 post-head
   transform ($\alpha_{\mathrm{logit}}$ and `softcap_f32`) inside each vocabulary chunk and its
   custom VJP tail before `log_softmax(-1)`. Because `softcap_f32` is a pure graph of contracted
   `Array` primitives (`Abs`, `Mul`, `Add`, `Sub`, `Div`, `Exp`, `Neg`, `Where`), reverse-mode AD
   differentiates through it with 0-ULP `Device::Gpu == Device::Cpu` parity and 0-ULP agreement
   between chunked and unchunked loss.
3. **PEFT adapter persistence & fail-closed guards**: Float and block-quantised GGUF Muse-Glimmer
   models train via LoRA / QLoRA across all 8 block projections (`Q, K, V, O, AttnGate, Gate, Up,
   Down`) and save/reload standard PEFT `adapter_model.safetensors` + `adapter_config.json`.
   `merge_into` / safetensors export and norm `modules_to_save` on GGUF-loaded `muse-glimmer`
   models fail closed (`Error::Unsupported`) because GGUF conversion folds `1 + w` and
   `qk_scale_factor` into the 1-D `F32` norms without an HF `config.json`.

---

## 4. Test & Mutation Obligations

`crates/rustmlx/tests/muse_glimmer.rs` enforces:
1. **0-ULP `Device::Gpu == Device::Cpu == reference`** forward logits parity across mixed SWA +
   global NoPE blocks (both `F32`/quantised `Q8_0` and `BF16` + `--f32-residual`).
2. **0-ULP invariance** across uncached `hidden_states`, one-shot cached prefill (`F32` KV store),
   chunked prefill, and token-by-token decode past the sliding-window boundary ($T > W$).
3. **0-ULP `Device::Gpu == Device::Cpu` QLoRA training parity** (initial $B = 0$ bit-identity,
   chunked == unchunked loss & gradients with `LOSS_CHUNK_ROWS_FORCE`, multi-step AdamW loss
   decrease, and PEFT save/reload bit-identity including `self_attn.gate_proj`).
4. **Non-equivalent mutation checks**: omitting post-embedding RMSNorm, swapping interleaved RoPE
   for split-half NeoX RoPE, applying RoPE or SWA to global NoPE layers, using `1e-5` instead of
   `1e-8` on post-norms, omitting `attn_gate`, or omitting `logit_scale` / `softcap_f32` must each
   fail the reference equality check.

---

## 5. Muse Glimmer 1.5

`Muse-Glimmer-1.5-30B` (release `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`) has the same text decoder as
`Muse-Glimmer-30B`: no loader or kernel change is needed, every equation above applies unchanged.
What differs is data:

- **Weights.** Every linear, `token_embd.weight` and the output head are `Q4_K` (the 1.0 file keeps
  `Q8_0` for these); the norms are F32. The gathered `Q4_K` embedding rows and the `Q4_K`
  $202048 \times 6656$ head go through the existing quantised paths.
- **Context.** `context_length = 1048576`. Nothing is sized from it: a cache grows with the tokens
  stored (`53 248` B per token, all 52 layers keep K and V in the bf16 store, so about 3.5 GB at
  32k and 55.8 GB at 1M). `serve -c 1048576` is refused at startup under exact attention (peak 90.8 GB
  against the 75 GB working set) and accepted with `--attn flash`. SWA layers are a mask over the full
  cache, not a ring: a ring per SWA layer would cut the per-token cost to the 13 global layers
  (13 312 B, 13.9 GB at 1M).
- **Chat template.** The embedded template renders `Reasoning strength: N.` from
  `reasoning_effort` in `low | medium | high | xhigh` (8, 32, 256, 512; default `xhigh`) and raises
  on anything else, so there is no off level; `to=commentary` messages end with `<|eom|>`. How a
  request's controls map onto it, and how commentary is served, is in
  [SERVE_REFERENCE.md](SERVE_REFERENCE.md#tool-calling).
- **Tokenizer.** `tokenizer.ggml.pre = inkling2`, the vocabulary of 1.0.

Measured on an M3 Ultra against `llama-perplexity` (llama.cpp master, 2026-12-19, Metal) on the same
GGUF, 12 chunks of 512 tokens of this repository's docs (3 060 scored tokens, Fast mode): PPL 6.1883 against
6.1885, mean KLD `1e-6` (maximum `6e-5`), same top-1 on 100 % of positions. Tokenisation of 12 strings (control
tokens as text and parsed) equals `llama-tokenize`'s ids; the chat template renders byte for byte like
Python jinja2 and like llama-server's `/apply-template`
(`tests/muse15_template.rs` runs a synthetic template written for this repository, with the real one's control
tokens, channels, tool sections and Jinja features and placeholder prose, against jinja2 goldens made by
`scripts/gen_template_fixtures.py synthetic`; no vendor template text is committed. To check the real template on a
machine that has the model, run `python3 scripts/gen_template_fixtures.py local` (jinja2 3.1.6) and
`cargo test -p rustmlx --test real_template_local -- --nocapture`: it renders the template read from the GGUF
header and compares with goldens kept in the git-ignored `tests/fixtures/local/`, and prints a skip message when the
model or the goldens are absent. 2026-12-19: 18 of 18 cases identical). Speed (flash attention, 2048-token chunks): prefill 216 tok/s at 8k and 177 tok/s
at 32k, decode 23.9 and 21.7 tok/s at 8k and 32k, 26.4 at 64 tokens of context since the T1 short-context decode attention (llama-server: 35 / 31 / 29 tok/s; breakdown and the Q4_K weight-layout finding in [PERFORMANCE.md](PERFORMANCE.md#muse-glimmer-15-30b-q4_k-decode-december-2026)); peak resident 15.8 GB, peak footprint 19.8 GB (8k)
and 23.9 GB (32k).
