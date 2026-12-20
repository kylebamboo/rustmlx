# FP Contract: Inkling 2 (`inkling2` / `inkling2_loop`) Looped MoE Subsystems

Companion to [FP_CONTRACT.md](FP_CONTRACT.md) and [FP_CONTRACT_KV_DTYPE.md](FP_CONTRACT_KV_DTYPE.md).
Pins the numerical definition of the Inkling 2 (`inkling2`) and Inkling 2 Loop (`inkling2_loop`,
e.g. `Inkling-2-Mini`) decoder architectures:

1. **Owned `tanh_f32` and `softcap_f32` / `SiTU` MoE activation** (zero Metal math-library calls).
2. **Per-head `l2_clip`, logarithmic position scaling `tau`, 16-D relative-position bias, and dynamic attention sinks** (`rope.dimension_count = 0`).
3. **4-tap depthwise causal short convolutions** (`shortconv.l_cache`, static + global dynamic head taps) with per-slot rolling caches.
4. **Depth-wise Block Attention Residuals** (`attn_res.block_size` + `mix_stack` / `mix`).
5. **Looped core schedule** (`[core_start, core_end) x num_passes`) with prelude resets and rank-`R` cross-pass forget/gain message controllers (`loop_{q,k,v,ffn}_ctrl_{down,gain,forget}`, `loop_msg_query`).
6. **Biased sigmoid top-`k` scaled MoE routing** (`exp_probs_b`, `eps = 1e-20`, `route_scale`), final logit softcapping, and unpadded vocabulary slicing (`0..vocab_size_unpadded`).

Every operation below has a pure-Rust reference (`reference::inkling2`) and runs as `Array` graphs of
contracted T2 primitives plus one dedicated T2 kernel, `Prim::RelSinkAttention`
(`rel_sink_attention.metal`, §2), so `Device::Gpu` and `Device::Cpu` produce bit-identical (`0 ULP`)
outputs on every run under `ExecMode::Exact`. Under `ExecMode::Fast` (the `generate` / `serve`
default) two Tier T1 kernels may replace T2 paths on the GPU: `Prim::FastRelSinkAttention`
(`fast/rel_sink_attn_t1.metal`: the tile prefill for `Tq >= 16`, and for `Tq <= 4` and `D` 64 / 128 / 256 a split-K decode pair `t1_attn_rel_sink_decode_*` + `_reduce` that merges the splits with the zero sink; gpt-oss uses it for every decode step, Inkling 2's own forward still gates on `Tq >= 16`) and `Prim::FastShortConv` (`fast/shortconv_t1.metal`, §3);
these are outside the 0-ULP guarantee. The MoE decode node shares `gguf_moe.metal` with the other
GGUF MoE architectures.

---

## 1. Owned `tanh_f32`, `softcap_f32`, and `situ_f32`

Metal math-library `tanh` is forbidden under the T2 contract ([FP_CONTRACT.md](FP_CONTRACT.md) "Not promised").
`tanh_f32(x)` is defined as a two-branch `f32` graph composition over `reference::ops` and `UnaryOp::Exp`
(`reference::math::exp_f32`), with every intermediate rounded in `f32` (no FMA contraction):

- Let `a = abs(x)` (sign-bit clear).
- **Small-magnitude minimax polynomial (`a < 0.625`, `CompareOp::Lt` on bit-flushed operands):**
  - `z = x * x`
  - `P0 = -3.333328e-1_f32`, `P1 = 1.3331442e-1_f32`, `P2 = -5.3739716e-2_f32`,
    `P3 = 2.063909e-2_f32`, `P4 = -5.7049887e-3_f32`
  - `p = ((((P4 * z + P3) * z + P2) * z + P1) * z + P0)`
  - `poly = x + (x * (z * p))`
  (Maps `+-0.0 -> +0.0` under IEEE RNE and avoids `1 - exp(-2|x|)` cancellation near `0`.)
- **Large-magnitude overflow-free exponential ratio (`!(a < 0.625)`, including `+-inf` and `NaN`):**
  - `e = exp_f32(a * -2.0_f32)` (`0.0` at `+inf`, canonical `NaN` at `NaN`)
  - `mag = (1.0_f32 - e) / (1.0_f32 + e)`
  - `rat = select(x < 0.0_f32, neg(mag), mag)`
- `tanh_f32(x) = select(a < 0.625_f32, poly, rat)` (`<= 1 ULP` from exact `tanh` across `f32`, `0 ULP` `GPU == CPU`).

### Soft-capping and `SiTU` expert activation
For positive finite `cap`, `beta = activation.situ_beta`, and `lb = activation.situ_linear_beta`:
- `softcap_f32(x, cap) = tanh_f32(x * (1.0_f32 / cap)) * cap`.
- `sigmoid_f32(x) = 1.0_f32 / (1.0_f32 + exp_f32(x * -1.0_f32))`.
- `situ_f32(gate, up, beta, lb)`:
  1. `g_act = softcap_f32(gate, beta) * sigmoid_f32(gate)`.
  2. `u_act = softcap_f32(up, lb)` when `lb > 0.0`, else `up`.
  3. `situ_f32 = g_act * u_act`.

---

## 2. Per-Head `l2_clip`, Log-Scale `tau`, Relative-Position Bias, and Dynamic Sinks

Let `D` be `embedding_length`, `H` be `attention.head_count`, `H_kv` be `attention.head_count_kv`,
`D_h = attention.key_length == attention.value_length`, `D_rel = attention.relative_length`,
`E_rel = attention.relative_extent`, `W_swa = attention.sliding_window`, and `dt` be the model
activation dtype (`f32` for quantised-embedding GGUF files or `--f32-residual`; `R_dt(v)` rounds to `dt`).

1. **`l2_clip(x, scale, threshold)` over last axis of width `K` (`f32`):**
   - `u = f32(x) * f32(scale)` if `scale` is present, else `f32(x)`.
   - `ss = sum(u * u, axis=-1)` (contract reduction tree).
   - `denom = maximum(sqrt(ss), threshold)` (`BinaryOp::Maximum`).
   - `clip = (u / denom) * threshold` (`f32`, rounded to `dt` when feeding `dt` attention).
2. **Logarithmic position scale `tau(pos)` (`f32`, applied on non-SWA global layers only):**
   - For 0-based token position `pos`:
     `ratio = maximum(((pos as f32) + 1.0_f32) * (1.0_f32 / (log_scale_floor as f32)), 1.0_f32)`.
   - `tau(pos) = (log_f32(ratio) * log_scale_alpha) + 1.0_f32`.
3. **NoPE relative-position + dynamic-sink GQA attention:**
   - Given normalized attention inputs `inp_q, inp_k, inp_v` (`[B, T, D]` in `dt`):
     - `Q_raw = linear(attn_q, inp_q).reshape([B, T, H, D_h])`
     - `K_conv = convolve(linear(attn_k, inp_k), attn_k_conv, dyn_k)` (`[B, T, H_kv * D_h]`), reshaped `[B, T, H_kv, D_h]`
     - `V_conv = convolve(linear(attn_v, inp_v), attn_v_conv, dyn_v)` (`[B, T, H_kv * D_h]`), reshaped `[B, T, H_kv, D_h]`
     - `R_raw = linear(attn_rel, inp_q).reshape([B, T, H, D_rel])`
   - Head clipping and parameterless V-norm (`f32`):
     - `Q = l2_clip(Q_raw, Some(attn_q_clip), qk_clip)` (`attn_q_clip` `[H, D_h]`)
     - `K = l2_clip(K_conv, None, qk_clip)`
     - `V = rms_norm(f32(V_conv), 1_{D_h}, rms_norm_eps)`
     - `R = l2_clip(R_raw, Some(attn_rel_clip), relative_clip)` (`attn_rel_clip` `[H, D_rel]`)
     - On global (`!is_swa`) layers: `Q = Q * tau`, `R = R * tau`.
     - Round `Q, K, V` to `dt`; in cached mode, `K, V` write into logical slot `il` (`0..N_slot`) in
       `KvCacheConfig::store_dt(dt)` ([FP_CONTRACT_KV_DTYPE.md](FP_CONTRACT_KV_DTYPE.md)) and are read
       in place by `Prim::RelSinkAttention` (`rel_sink_attention.metal` ↔
       `reference::inkling2::rel_sink_attention_row`, `D_h <= 256`) over only the visible key window
       `p_k in [w_0, min(p_q, T_kv - 1)]` (`w_0 = max(0, p_q + 1 - W_swa)` on SWA layers, `0` on global
       layers) without widening `[0..T_kv)` `BF16`/`F16` KV stores to `F32` or uploading host bias masks.
   - Relative-position bias and per-query dynamic sink (`f32`):
     - Let `E_layer = W_swa` on SWA layers and `E_rel` on global layers.
       `attn_rel_bias` (`[E_layer, D_rel]` in `f32`) is zero-padded with one trailing zero row at index
       `E_layer` -> `B_pad` (`[E_layer + 1, D_rel]`).
     - `sinks = f32(linear(attn_sink_proj, inp_q))` (`[B, T, H]`), transposed to `[B, H, T, 1]`.
     - `rel_table = matmul(R.transpose([0, 2, 1, 3]), B_pad^T) - sinks` (`[B, H, T, E_layer + 1]`, `f32`).
     - For query `i` at position `p_q = offset + i` and visible key `p_k in [w_0, min(p_q, T_kv - 1)]`:
       - Distance `d = p_q - p_k`; bucket `b(p_q, p_k) = min(d, E_layer)`.
       - Pre-softmax logit (`f32`, with explicit `+ 0.0_f32` canonicalizing `-0.0 -> +0.0` as in additive
         `+0.0` mask visibility):
         `score[b_s, h, i, p_k] = (f32(R_dt(dot_chain(Q[b_s, h, i], K[b_s, h_kv, p_k]))) * rsqrt(D_h as f32) + rel_table[b_s, h, i, b(p_q, p_k)]) + 0.0_f32`.
     - Zero-sink softmax: place the `0.0_f32` sink at reduction-tree column `0` and each visible key `p_k`
       at tree column `p_k + 1` (`first_l = (t + 256 - (w_0 + 1) % 256) % 256`, matching
       `reference::kvcache::slotted` and 0-ULP bit-identical to prepending `[0.0_f32]` to `[0..T_kv)` for
       finite non-overflowing evicted K/V), round each visible probability `p_l = R_dt(exp(s_l - m) / sum)`
       to `dt`, and accumulate `dot_chain(l = 0..n_vis-1, p_l, V[b_s, h_kv, w_0 + l, dd])` stored once in
       `dt` (`0.0` when `n_vis == 0`). Reverse-mode autodiff (`grad.rs`) differentiates through the
       256-aligned SWA-windowed defining graph `unfused_rel_sink_attention`.
   - Output gate and post-attention shortconv:
     - `gated = attn_ctx * R_dt(sigmoid_f32(f32(linear(attn_gate, inp_q))))`.
     - `attn_out = convolve(linear(attn_output, gated), attn_post_conv, None)`.

---

## 3. Causal Short Convolutions (`convolve`, `K_conv = shortconv.l_cache >= 2`)

Each logical slot `il in 0..N_slot` holds a rolling state buffer of `K_conv - 1` rows across the slot's
concatenated conv channels `C_total = 2 * (H_kv * D_h) + 2 * D` (`K`, `V`, `attn_post`, `ffn_post`),
zero-initialized at position `0`.

Given `past` (`[B, K_conv - 1, C]` in `f32`), `cur` (`[B, T, C]` in `dt`), `weight` (`[C, K_conv]` in `f32`),
and optional `dynamic` (`[B, T, H_kv, K_conv]` in `f32`, present on global-layer `K` and `V` convs):

1. `x = concat([past, f32(cur)], axis=1)` (`[B, K_conv - 1 + T, C]`, `f32`);
   updated slot history is `x[:, T .. T + K_conv - 1, :]`.
2. Static causal depthwise conv (sequential left fold in ascending tap order `j = 0, 1, ..., K_conv - 1`,
   where `j = 0` is oldest lag `t - (K_conv - 1)` and `j = K_conv - 1` is current token `t`):
   `out = sum_{j=0}^{K_conv - 1} (x[:, j .. j + T, :] * weight[:, j])`.
3. Optional dynamic per-KV-head taps (sequential left fold in ascending `lag = 0, 1, ..., K_conv - 1`,
   where `lag = 0` weights current token `t` at window offset `K_conv - 1 - lag`, matching `inkling2.cpp`):
   `win_lag = x[:, (K_conv - 1 - lag) .. (K_conv - 1 - lag + T), :].reshape([B, T, H_kv, D_h])`;
   `out = out + (win_lag * dynamic[:, :, :, lag..lag+1]).reshape([B, T, C])`.
4. Scaled residual (`f32`, rounded once to `dt`):
   `n_eff = ((if dynamic.is_some() { 2 } else { 1 }) * K_conv + 1) as f32` (`5.0` static, `9.0` dynamic);
   `y = R_dt((f32(cur) + out) * rsqrt(n_eff))`.

---

## 4. Depth-Wise Block Attention Residuals (`mix`) and Block Boundaries

1. **`mix(blocks, cur, query)` (`f32`, rounded once to `dt`):**
   - Given `n = blocks.len()` saved block tensors `[b_0, ..., b_{n-1}]` (`[B, T, D]`), `cur` (`[B, T, D]`),
     and `query` (`[Q_cnt, D]` in `f32`, `Q_cnt in {1, 3, 4}`):
   - Normalize each tensor with unit-gamma `rms_norm(..., 1_D, 1e-6_f32)` in `f32` and stack along depth
     in **reverse-chronological block order followed by `cur`**:
     `states = [norm(b_{n-1}), norm(b_{n-2}), ..., norm(b_0), norm(cur)]` (`[B, T, n + 1, D]`, `f32`).
   - Scores: `scores = matmul(query, states^T) * rsqrt(D as f32)` (`[B, T, Q_cnt, n + 1]`, `f32`).
   - `probs = softmax(scores, -1)` (`[B, T, Q_cnt, n + 1]`, `f32`).
   - `mixed = R_dt(matmul(probs, states))` (`[B, T, Q_cnt, D]` in `dt`).
2. **Intra-block residual vs block boundary (`B_res = attn_res.block_size`):**
   - At physical layer `ip`: let `inp_sa = cur`.
   - After self-attention (`attn_out`):
     - If `ip % B_res == 0`: push `inp_sa` onto `blocks`, and set `ffn_inp = attn_out` (starts a new
       block residual stream without adding `inp_sa`).
     - Else (`ip % B_res != 0`): `ffn_inp = inp_sa + attn_out`.
   - After MoE FFN (`ffn_out`): `cur_next = ffn_inp + ffn_out` on every layer.

---

## 5. Biased Sigmoid Top-`k` Scaled MoE (`situ_beta`, `situ_linear_beta`, `route_scale`)

For FFN input `h` (`[N, D]` in `dt`, after `mix` -> optional `loop_control` -> `rms_norm(ffn_norm, eps)`):
1. `logits = linear(f32(ffn_gate_inp), f32(h))` (`[N, E]`, `f32`, `expert_router_f32 = true`); `probs = sigmoid_f32(logits)`.
2. `sel = probs + f32(exp_probs_b)` when `exp_probs_b` is present, else `probs`.
3. `idx = top_k(sel, k)` (`[N, k]`, contract `Prim::TopK`: bit-flushed descending order, ties to lower
   expert index, output indices in ascending order).
4. Unbiased weights gathered at `idx`: `w_raw = gather_last(probs, idx)` (`[N, k]`, `f32`).
5. Renormalize with `eps_w = 1e-20_f32` and scale by `route_scale` (`expert_weights_scale`, default `1.0`):
   `w_sum = sum(w_raw, axis=-1, keepdims=true) + 1e-20_f32`;
   `w = R_dt((w_raw / w_sum) * route_scale)` (`[N, k]`).
6. Merged gate/up expert matmul (`MoeBucket` + `gather_gguf_matmul` for quantised experts, `gather_matmul`
   for float experts):
   - `gate_up = expert_mm(ffn_gate_up_exps, h, idx)` (`[N, k, 2 * D_ff]` in `dt`);
     `gate = f32(gate_up[.., 0..D_ff])`, `up = f32(gate_up[.., D_ff..2*D_ff])`.
   - `act = R_dt(situ_f32(gate, up, situ_beta, situ_linear_beta))` (`[N, k, D_ff]`).
   - `down = expert_mm(ffn_down_exps, act, idx)` (`[N, k, D]`).
7. Combine in ascending slot order `s = 0, 1, ..., k - 1` (sequential left fold):
   `moe_out = sum_{s=0}^{k - 1} (down[:, s, :] * w[:, s..s+1])`.

---

## 6. Looped Core Schedule (`inkling2_loop`) and Final Output Head

Parameters: physical layers `N_phys`, `0 < core_start < core_end <= N_phys` (both multiples of `B_res`),
`num_passes >= 2` (fixed loop; `loop.varying = true` is refused fail-closed), `gate_rank >= 1`.
Total logical cache slots: `N_slot = N_phys + (num_passes - 1) * (core_end - core_start)`.

1. **Input embedding:** `cur = rms_norm(embed(tokens), token_embd_norm, rms_norm_eps)`, `blocks = []`.
2. **Prelude (`ip = 0 .. core_start`, slot `il = ip`):** run `build_layer(il, ip)` without loop messages.
   Save `prelude = cur` and `prelude_blocks = blocks.clone()`.
3. **Looped core (`pass = 0 .. num_passes`):**
   - On `pass == 0`: for `ip in core_start .. core_end`, slot `il = ip`, run `build_layer(il, ip)` without
     loop messages.
   - On `pass > 0`:
     - Extract the previous pass's bank: `bank = blocks[prelude_blocks.len() + 1 ..].to_vec()`,
       `bank_out = cur`.
     - **Reset to prelude:** `cur = prelude.clone()`, `blocks = prelude_blocks.clone()`.
     - For `ip in core_start .. core_end`:
       - Logical cache slot `il = N_phys + (pass - 1) * (core_end - core_start) + (ip - core_start)`.
       - `messages = mix(&bank, &bank_out, loop_layers[ip - core_start].msg_query)` (`[B, T, 4, D]`),
         supplying `[msg_Q, msg_K, msg_V, msg_FFN]`.
       - Each of the 4 sub-inputs (`Q`, `K`, `V` after `attn_res` mixing and before input `rms_norm`;
         `FFN` after `ffn_res` mixing and before `ffn_norm`) is modulated by `loop_control(inp, msg_c, c)`:
         1. `g_in = R_dt(concat([rms_norm(f32(inp), 1_D, 1e-6), rms_norm(f32(msg_c), 1_D, 1e-6)], -1))` (`[N, 2*D]`).
         2. `h_r = linear(ctrl_down[c], g_in)` (`[N, gate_rank]`).
         3. `gain = R_dt(tanh_f32(f32(linear(ctrl_gain[c], h_r))))` (`[N, D]`).
         4. `forget = R_dt(tanh_f32(f32(linear(ctrl_forget[c], h_r))))` (`[N, D]`).
         5. `controlled = (inp - (forget * inp)) + (gain * msg_c)`.
4. **Coda (`ip = core_end .. N_phys`, slot `il = ip`):** continues from the last pass's `(cur, blocks)`
   without loop messages.
5. **Output head:**
   - `h_out = rms_norm(mix(&blocks, &cur, output_res_query), output_norm, rms_norm_eps)` (`[N, D]`).
   - `raw_logits = f32(linear(output, h_out))` (`[N, vocab_size]`, `f32`).
   - If `final_logit_softcapping != 0.0`: `capped = softcap_f32(raw_logits, final_logit_softcapping)`,
     else `raw_logits`.
   - Slice unpadded vocabulary: `logits = capped[:, 0..vocab_size_unpadded]`.
