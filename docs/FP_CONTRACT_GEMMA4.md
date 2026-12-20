# Floating-Point Contract: Gemma 4 (`gemma4`)

This companion contract specifies the exact floating-point, schedule, and tokenizer semantics of
**Gemma 4** (`general.architecture = "gemma4"`, including dense checkpoints such as
`gemma-4-31B-it` and parallel Dense + 128-expert MoE checkpoints such as `gemma-4-26B-A4B-it`, plus
community fine-tunes sharing the `gemma4` GGUF architecture) for inference and LoRA / QLoRA
fine-tuning. All arithmetic inherits Tier-2 (`Device::Gpu == Device::Cpu`, 0-ULP) from
[FP_CONTRACT.md](FP_CONTRACT.md) and the owned `tanh_f32` / `softcap_f32` transcendentals from
[FP_CONTRACT_INKLING2.md](FP_CONTRACT_INKLING2.md); no Metal math-library transcendentals are used.
Gemma 4 has no shader file of its own, but it added code to shared ones: the T2 MoE decode node
`Prim::GatherGgufGeglu` runs `rx_geglu_f32` (§1) inside the fused gate + up kernels of
`gguf_moe.metal`, and the T1 (`ExecMode::Fast`) GGUF MoE tiles in `fast/gguf_mm_t1.metal` have a GeGLU
epilogue. Under `ExecMode::Fast`, `fast/flash_attn_t1.metal` and `fast/flash_attn_wide_t1.metal` (prefill) and the split-K decode kernels
also run the `d = 512` global layers (§2.3).

---

## 1. Owned `gelu_tanh_f32` and `geglu_f32`

Gemma 4 feed-forward blocks (both dense and routed MoE experts) use the `tanh`-approximated GeGLU
activation (`LLM_FFN_GELU` in `llama.cpp`). With `f32` constants:

- $a = \text{GELU\_COEF\_A} = 0.044715_{\text{f32}}$
- $c = \text{SQRT\_2\_OVER\_PI} = 0.7978846_{\text{f32}}$ (`0x3f4c422a`)

and every `+` / `*` evaluated as a separate IEEE-754 RNE + FTZ/DAZ operation (`reference::ops::{add,
mul}`, no contraction):

$$\mathrm{poly}(x) = 1.0 + a \cdot (x \cdot x)$$
$$\mathrm{arg}(x) = (c \cdot x) \cdot \mathrm{poly}(x)$$
$$\mathrm{gelu\_tanh\_f32}(x) = (0.5 \cdot x) \cdot \bigl(1.0 + \mathrm{tanh\_f32}(\mathrm{arg}(x))\bigr)$$

where $\mathrm{tanh\_f32}$ is the owned Cephes polynomial / `exp_f32` rational evaluation defined
in [FP_CONTRACT_INKLING2.md](FP_CONTRACT_INKLING2.md) §1. For gate $g \in \mathrm{dt}$ and up-projection
$u \in \mathrm{dt}$:

$$\mathrm{geglu}(g, u) = R_{\mathrm{dt}}\!\bigl(\mathrm{gelu\_tanh\_f32}(\text{f32}(g)) \cdot \text{f32}(u)\bigr)$$

---

## 2. Heterogeneous 5:1 SWA / Global Attention & Proportional RoPE

Let $D$ be `embedding_length`, $L$ be `block_count`, $H$ be `attention.head_count`, $W$ be
`attention.sliding_window` (`1024`), and $\varepsilon = \text{f32}(\text{layer\_norm\_rms\_epsilon})$
(`1e-6`).

### 2.1 Fail-Closed Variant Scope

- `attention.shared_kv_layers` must be `0` (or absent) and `embedding_length_per_layer_input` must
  be `0` (or absent); checkpoints setting either $> 0$ (e.g. `E2B`/`E4B` KV-sharing PLE mobile
  variants) or fused `blk.{i}.attn_qkv.weight` are refused fail-closed with `Error::Unsupported`
  naming the feature.
- Per-layer $\mathrm{is\_swa}[i]$ ($i \in [0, L)$) is read from
  `attention.sliding_window_pattern` (`[true, true, true, true, true, false, ...]` 5:1 cycle).
- Per-layer head dimension and KV head count:
  - $d_i = \text{attention.key\_length\_swa}$ (`256`) if $\mathrm{is\_swa}[i]$ else
    $\text{attention.key\_length}$ (`512`), requiring `value_length[_swa] == key_length[_swa]`.
  - $H_{kv, i} = \text{attention.head\_count\_kv}[i]$ (scalar or length-$L$ integer array; e.g.
    `8` on SWA layers and `2` on global layers for `26B-A4B`, `16` / `4` for `31B`).

### 2.2 Embedding Scale

Token embeddings are multiplied by $\sqrt{D}$ immediately after lookup:

$$x^{(0)} = R_{\mathrm{dt}}\!\bigl(\text{f32}(\mathrm{embed}(\text{tokens})) \cdot \sqrt{\text{f32}(D)}\bigr)$$

### 2.3 Per-Layer Attention, `k_eq_v`, Parameterless V-Norm, and `scale = 1.0`

Given block input $x^{(i)} \in \mathrm{dt}^{[B, T, D]}$:

1. **Pre-attention norm**: $h = \mathrm{rms\_norm}(x^{(i)}, w_{\mathrm{attn\_norm}, i}, \varepsilon)$.
2. **Q/K/V projections with `k_eq_v` fallback**:
   - $q_0 = \mathcal{L}_{Q, i}(h) \in \mathrm{dt}^{[B, T, H \cdot d_i]}$
   - $k_0 = \mathcal{L}_{K, i}(h) \in \mathrm{dt}^{[B, T, H_{kv, i} \cdot d_i]}$
   - If `blk.{i}.attn_v.weight` is present ($\mathrm{has\_v\_proj}_i = \text{true}$, SWA layers),
     $v_0 = \mathcal{L}_{V, i}(h)$; otherwise (`k_eq_v` global layers), $v_0 = k_0$ (raw pre-norm,
     pre-RoPE $K$ projection).
3. **QK-norm and parameterless V-norm** (over head axis $d_i$):
   $$q_1 = \mathrm{rms\_norm}(q_0, w_{q\_\mathrm{norm}, i}, \varepsilon), \quad
     k_1 = \mathrm{rms\_norm}(k_0, w_{k\_\mathrm{norm}, i}, \varepsilon), \quad
     v_1 = \mathrm{rms\_norm}(v_0, \mathbf{1}_{d_i}, \varepsilon)$$
4. **Split-half (NeoX) RoPE (`traditional = false`)**:
   - If $\mathrm{is\_swa}[i]$: standard split-half RoPE over $d_i$ features with base
     $\theta_{\mathrm{swa}}$ (`rope.freq_base_swa`, `10000.0`).
   - If $\neg \mathrm{is\_swa}[i]$: proportional split-half RoPE over $d_i$ features with base
     $\theta_{\mathrm{global}}$ (`rope.freq_base`, `1000000.0`) and optional `rope_freqs.weight`
     (`F32 [d_i / 2]`), dividing `inv_freq[m]` in `f64` by `f64(rope_freqs[m])` (`+inf` maps to
     `0.0`; `1e30` divides directly in `f64` and flushes `sin` to `+0.0`).
5. **Unit-scale causal / SWA attention (`scale = 1.0_f32`)**:
   `attn_q_norm` absorbs query scaling, so SDPA uses $s = 1.0_{\text{f32}}$ and mask
   `AttnMask::Causal { offset, window: w_i }` ($w_i = W$ if $\mathrm{is\_swa}[i]$ else $0$).
   - Per-layer $0 < d_i \le 512$ evaluates directly via `Prim::Attention` (`attention.metal`,
     `RX_ATTN_MAX_D = 512`), reading 16-bit `BF16` / `F16` KV cache buffers in place without `F32`
     widening copies (0-ULP bit-identical to `reference::attention::attention_row`, and natively
     differentiable through `grad::unfused_attention`).
   - On cached SWA layers ($w_i = W > 0$) over flat KV storage (`ring = 0`), `KvCache::attend_window`
     normatively slices the KV view starting at $w_0 = \max(0, \text{offset} + 1 - W) \mathbin{\&} \neg 255$
     (`Exact`, preserving $(j - w_0) \equiv j \pmod{256}$ 256-lane `rx_tg_sum` tree congruence) or
     $\mathbin{\&} \neg 127$ (`Flash`, preserving 128-key segment alignment) with relative query
     offset $\text{offset} - w_0$ — 0-ULP bit-identical to scanning $[0, \text{need})$ (for finite
     non-overflowing evicted K/V on `Exact`; unconditionally on `Flash`) while bounding SWA decode
     reads to $< W + 256$ keys at any context length.
   - If `AttnImpl::Flash` is opted in, every layer runs flash (`Prim::FlashAttention`), the global
     layers' $d_i = 512$ included (flash covers $D \le 512$: [FP_CONTRACT_FLASH_KV.md](FP_CONTRACT_FLASH_KV.md),
     "Head dims above 256"). This is the T2 path (`--exact` / `--t2`, and every library / training
     entry point); earlier builds ran $d_i > 256$ layers as `AttnImpl::Exact` here.
   - Under `ExecMode::Fast` (the `generate` / `serve` default) with an unquantised, unwindowed cache,
     `KvCache::attend_window_mode` sends every layer with $d_i \in \{256, 512\}$ to the T1 kernels
     instead, whatever `--attn` says: `flash_attn_t1` for prefill calls of at least
     `T1_FLASH_MIN_TQ` rows and the split-K FlashDecoding kernel for decode of up to 4 rows at any key count
     (before December 2026 only from 256 visible keys: at 64 keys the T2 flash decode took 46 us per call
     against 17 us). These are T1 (not 0-ULP against the CPU). A T1 call those kernels do not take (5 to 15 rows:
     above the T1 decode cap and below the T1 prefill minimum) runs T2 flash, at every $d_i \le 512$, which
     is the CPU stream's definition.
6. **Output projection, post-attention norm, and residual**:
   $$u = R_{\mathrm{dt}}\!\left(x^{(i)} + \mathrm{rms\_norm}\bigl(\mathcal{L}_{O, i}(a),\, w_{\mathrm{post\_attn\_norm}, i},\, \varepsilon\bigr)\right)$$

---

## 3. Dense vs Parallel Dense + 128E MoE GeGLU Feed-Forward & Layer Scalar

### 3.1 Dense Block (`blk.{i}.ffn_gate_inp.weight` absent, e.g. `gemma-4-31B-it`)

$$h_f = \mathrm{rms\_norm}(u, w_{\mathrm{ffn\_norm}, i}, \varepsilon)$$
$$y_f = \mathcal{L}_{\mathrm{Down}, i}\!\Bigl(\mathrm{geglu}\bigl(\mathcal{L}_{\mathrm{Gate}, i}(h_f),\, \mathcal{L}_{\mathrm{Up}, i}(h_f)\bigr)\Bigr)$$
$$y_{\mathrm{comb}} = \mathrm{rms\_norm}(y_f, w_{\mathrm{post\_ffw\_norm}, i}, \varepsilon)$$

### 3.2 Parallel Dense + Sparse MoE Block (`blk.{i}.ffn_gate_inp.weight` present, e.g. `gemma-4-26B-A4B-it`)

1. **Shared dense GeGLU branch**:
   $$h_1 = \mathrm{rms\_norm}(u, w_{\mathrm{ffn\_norm}, i}, \varepsilon)$$
   $$y_1 = \mathrm{rms\_norm}\!\left(\mathcal{L}_{\mathrm{Down}, i}\!\Bigl(\mathrm{geglu}\bigl(\mathcal{L}_{\mathrm{Gate}, i}(h_1),\, \mathcal{L}_{\mathrm{Up}, i}(h_1)\bigr)\Bigr),\, w_{\mathrm{post\_ffw\_norm\_1}, i},\, \varepsilon\right)$$
2. **Router over post-attention residual $u$** (computed in `f32`):
   $$r_{\mathrm{in}} = \Bigl(\mathrm{rms\_norm}\bigl(\text{f32}(u),\, \mathbf{1}_D,\, \varepsilon\bigr) \cdot \tfrac{1}{\sqrt{\text{f32}(D)}}\Bigr) \odot s_{\mathrm{gate\_inp}, i}$$
   $$\ell = \mathcal{L}_{\mathrm{router}, i}(r_{\mathrm{in}}) \in \text{F32}^{[B \cdot T, E]}$$
   `(idx, w_route) = moe::route(ell, K, norm = true, dt)` (softmax over $E$, top-$K$ ascending
   expert IDs, renormalised by fixed-tree sum).
3. **128-expert GeGLU branch with per-expert down scale**:
   - $h_2 = \mathrm{rms\_norm}(u, w_{\mathrm{pre\_ffw\_norm\_2}, i}, \varepsilon)$, broadcast across
     the $K$ selected slots to $[B \cdot T, K, D]$.
   - Fused `blk.{i}.ffn_gate_up_exps.weight` (`[E, 2 \cdot F_{\mathrm{exp}}, D]`) is split along
     axis 1 at load time into whole-row `GateExps` (`0..F_exp`) and `UpExps` (`F_exp..2*F_exp`), an
     exact byte move preserving each output row's FMA chain.
   - $a_{\mathrm{exp}} = \mathrm{geglu}\bigl(\mathrm{GateExps}_i(h_2, \mathrm{idx}),\, \mathrm{UpExps}_i(h_2, \mathrm{idx})\bigr)$
   - $d_{\mathrm{exp}} = \mathrm{DownExps}_i(a_{\mathrm{exp}}, \mathrm{idx}) \in \mathrm{dt}^{[B \cdot T, K, D]}$
   - If `blk.{i}.ffn_down_exps.scale` (`F32 [E]`) is present, gather $s_e = s_{\mathrm{down}, i}[\mathrm{idx}]$
     (`[B*T, K, 1]`) and scale $d_{\mathrm{exp}} \leftarrow R_{\mathrm{dt}}(\text{f32}(d_{\mathrm{exp}}) \cdot s_e)$.
   - Combine in ascending expert-ID order via `moe::combine(w_route, d_exp)` and normalise:
     $$y_2 = \mathrm{rms\_norm}\bigl(\mathrm{combine}(w_{\mathrm{route}}, d_{\mathrm{exp}}),\, w_{\mathrm{post\_ffw\_norm\_2}, i},\, \varepsilon\bigr)$$
4. **Branch sum & outer post-FFN norm**:
   $$y_{\mathrm{comb}} = \mathrm{rms\_norm}\bigl(R_{\mathrm{dt}}(y_1 + y_2),\, w_{\mathrm{post\_ffw\_norm}, i},\, \varepsilon\bigr)$$

### 3.3 Residual & Per-Layer Scalar (`layer_output_scale`)

$$z = R_{\mathrm{dt}}(u + y_{\mathrm{comb}})$$
$$x^{(i+1)} = \begin{cases}
  R_{\mathrm{dt}}\!\bigl(\text{f32}(z) \cdot \alpha_{\mathrm{layer}, i}\bigr) & \text{if } \texttt{blk.\{i\}.layer\_output\_scale.weight} \text{ present} \\
  z & \text{otherwise}
\end{cases}$$

### 3.4 Output Head & `tanh` Softcap ($C = 30.0$)

1. $h_{\mathrm{out}} = \mathrm{rms\_norm}(x^{(L)}, w_{\mathrm{output\_norm}}, \varepsilon)$.
2. $z_0 = \mathcal{L}_{\mathrm{head}}(h_{\mathrm{out}})$ (`output.weight`, or tied `token_embd.weight`).
3. Apply `final_logit_softcapping` ($C = 30.0$) in `f32` via `softcap_f32` (`HeadPost`), shared by
   `logits_from_hidden` and `lora::train::target_nlls`.

---

## 4. Gemma 4 SPM-Style Raw-UTF-8 BPE Tokenizer (`tokenizer.ggml.model = "gemma4"`)

1. **Special / control splitting**: tokens with GGUF `token_type` `3` (control) or `4`
   (user-defined) are matched greedily (leftmost-longest) before normalisation.
2. **Whitespace escaping & newline splitting**: on normal text spans, every ASCII space `' '`
   (`0x20`) is replaced by `"▁"` (`U+2581`, no leading prefix added), and spans are split into
   alternating runs of non-`\n` and `\n` characters (`[^\n]+|[\n]+`).
3. **Newline shortcut & BPE merges**: if a chunk consists solely of `'\n'` and exists in
   `token_to_id`, its token ID is emitted directly; otherwise the chunk is split into UTF-8
   codepoints, merged by `(rank, left_pos)` over `tokenizer.ggml.merges`, and mapped through
   `token_to_id`, falling back per byte to `<0xXX>` uppercase hex tokens when a symbol is absent.
4. **Decoding**: `<0xXX>` byte tokens emit raw byte `0xXX`; normal tokens replace `"▁"` with `' '`.

---

## 5. Native LoRA / QLoRA & Test Obligations

- Every block's 2-D projections (`self_attn.{q,k,o}_proj`, `self_attn.v_proj` on layers with
  `attn_v.weight`, and dense `mlp.{gate,up,down}_proj`) are adaptable via `LoraAdapter` /
  `LoraTrainer` with PEFT path prefix `base_model.model.model.language_model.` (matching Hugging
  Face PEFT on `Gemma4ForConditionalGeneration`).
- `--targets` that name MoE experts or a shared expert (`experts`, `attn+experts`, `shared-expert`,
  ...) are refused: the 128 routed experts take no adapters, and Gemma 4 has no `shared_expert`
  (its always-on branch is the dense `mlp.*` above, adapted by `mlp` / `attn+mlp` / `all-linear`).
  `merge_into` / safetensors export, norm `modules_to_save`, `FullTrainer` and `imatrix` are refused
  on Gemma 4 GGUF models; deploy an adapter with `--adapter` or `serve --lora`.
- `crates/rustmlx/tests/gemma4/main.rs` enforces 0-ULP `Device::Gpu == Device::Cpu == reference` forward
  parity on both dense and parallel Dense+MoE `gemma4` GGUFs (including $d_i = 512$ global `k_eq_v`
  layers and $d_i = 256$ SWA layers past the window boundary), 0-ULP cache/chunk/decode invariance,
  0-ULP `Device::Gpu == Device::Cpu` QLoRA training + PEFT save/reload parity, `"gemma4"` BPE
  tokenizer + `<0xXX>` fallback round-trips, non-equivalent mutation checks, and fail-closed
  refusals (`shared_kv_layers > 0`, `embedding_length_per_layer_input > 0`, KV window/quant
  overrides).
