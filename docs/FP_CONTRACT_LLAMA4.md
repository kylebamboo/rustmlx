# FP Contract: Llama 4 (`llama4` / Scout & Maverick) Subsystems

Companion to [FP_CONTRACT.md](FP_CONTRACT.md), [FP_CONTRACT_ROPE.md](FP_CONTRACT_ROPE.md), and
[FP_CONTRACT_MOE_LORA.md](FP_CONTRACT_MOE_LORA.md). Pins the attention, routing, and RoPE
frequency-factor extensions required by `Llama4ForConditionalGeneration` (`general.architecture =
"llama4"`, e.g. **Llama-4-Scout-17B-16E** and **Llama-4-Maverick-17B-128E**).

Every step is a fixed composition of existing T2 primitives (`Array` / `reference::ops`), so
`Device::Gpu` and `Device::Cpu` produce identical bits on every run, and reverse-mode autodiff
(`LoraTrainer`) differentiates through both dense/attention LoRA and packed 3-D expert QLoRA.

---

## 1. iRoPE Schedule (`3` Chunked RoPE Layers + `1` Full-Context NoPE Layer)

Let `S_step = no_rope_layer_step` (`4` when chunked local attention is active; `0` disables NoPE
and chunking when `sliding_window == 0`), and `C_swa = attn_chunk_size` (`8192` tokens). Layer
`i in 0..num_layers` uses RoPE iff `S_step == 0 || (i + 1) % S_step != 0`.

### 1.1 Per-frequency RoPE factors (`rope_freqs.weight`)
When a GGUF checkpoint provides `rope_freqs.weight` (`[rotary_dim / 2]` in `f32`, precomputed
Llama-3 wavelength factors), each base inverse frequency `theta^(-2j / rotary_dim)` (`f64`) is
divided by `f64(rope_freqs[j])` before computing `tables_from_inv_freq`.

### 1.2 Chunked RoPE layers (`use_rope == true`)
1. **Interleaved RoPE (`traditional = true`):** `Q` and `K` are stored in native interleaved pair
   order `(2j, 2j + 1)` (not un-permuted on load) and rotated with `rope(..., traditional = true)`.
2. **Post-RoPE parameterless Q/K RMSNorm (`use_qk_norm`):** Enabled when `num_experts != 128`
   (true on Scout 16E, false on Maverick 128E). After RoPE, each head vector of `Q` and `K`
   (length `head_dim`) is normalised with unit gamma `1_{head_dim}` and `rms_norm_eps`:
   `Q = rms_norm(Q, 1_{head_dim}, eps)`, `K = rms_norm(K, 1_{head_dim}, eps)`.
3. **Disjoint chunked local causal mask (`C_swa = 8192`):** Query at absolute position
   `p = offset + r` lies in chunk `c = p / C_swa` and attends only to keys in its own chunk
   `c * C_swa <= j <= p` (`0.0` in `dt`, else `-inf`). Each active chunk `c` runs fused exact
   attention (`AttnImpl::Exact` / `Prim::Attention`) over the chunk's `<= C_swa` K/V rows with a
   local causal mask (`offset = p_start - c * C_swa`), so positions before and after `C_swa` use
   the exact same kernel and bounded `<= C_swa` key span.

### 1.3 Full-context NoPE layers (`use_rope == false`)
1. RoPE and post-RoPE Q/K RMSNorm are skipped.
2. **Attention temperature scaling:** For query at absolute position `p = offset + r`, with
   `floor_scale = 8192.0` and `attn_scale = 0.1`:
   `b = floor(((p as f32) + 1.0) / floor_scale) + 1.0` (`f32`),
   `temp(p) = R_dt(1.0 + attn_scale * log_f32(b))` (using the contract's owned `log_f32`; note
   `temp(p) == 1.0` for all `p < 8191`),
   `Q[.., r, :] = Q[.., r, :] * temp(p)`.
3. Standard full causal mask `0 <= j <= p`.

---

## 2. Sigmoid Pre-Input MoE Routing & Ungated Shared Expert

On sparse MoE layers (`(i + 1) % interleave_moe_layer_step == 0`):
1. **Raw-logit `top_k` selection:** Given token hidden state `h` (`[T, D]` in `dt`), router logits
   are widened to `f32`: `l = f32(router(h))` (`[T, E]`). The `k` active experts per token
   (`k = 1` on Scout and Maverick) are selected directly from `l` via `idx = top_k(l, k)`
   (`Prim::TopK`: bit-flushed comparison, `-0 == +0`, ties to lower expert index, ascending
   indices out).
2. **Sigmoid gating weight:** Selected logits `l_sel = gather_last(l, idx)` (`[T, k]`, `f32`) are
   mapped through the contract's `f32` sigmoid and rounded once to `dt`:
   `w = R_dt(sigmoid_f32(l_sel))` (`[T, k]`, no renormalization).
3. **Pre-input weighting (`weight_before_ffn`):** Unlike Qwen2/3-MoE (which scales expert outputs
   after `down_proj`), Llama 4 scales each routed slot's **input** before the expert projections
   (and before any packed-expert LoRA adapters on `switch_mlp.{gate,up}_proj`):
   `h_w = h.reshape([T, 1, D]).broadcast([T, k, D]) * w.reshape([T, k, 1])` (`[T, k, D]` in `dt`).
4. **Expert MLP & slot reduction:** `a = swiglu(gate_exps(h_w, idx), up_exps(h_w, idx))`,
   `y = down_exps(a, idx)` (`[T, k, D]`), folded sequentially across slots `s = 0..k`
   (`y[:, 0, :]` when `k == 1`).
5. **Ungated shared expert:** When `shared_expert.{gate,up,down}_proj` is present without
   `shared_expert_gate`, its output `shared_mlp(h)` is added directly: `out = y_routed + shared_mlp(h)`.
