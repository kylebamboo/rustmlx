# FP Contract: Qwen4 (`qwen4exp` / `qwen4_moe`) Subsystems

Companion to [FP_CONTRACT.md](FP_CONTRACT.md) and [FP_CONTRACT_LINEAR_ATTENTION.md](FP_CONTRACT_LINEAR_ATTENTION.md).
Pins the three subsystems that `qwen4exp` / `Qwen4-35B-A3B` adds on top of the Qwen3.5 Gated DeltaNet
hybrid + `SparseMoe` decoder:

1. Multi-stream low-rank **Hyper-Connections** (`hc_*`, replacing single-stream pre-norms and final `norm`).
2. **Lightning-Indexer Sparse Attention (QSA)** (`indexer.*`, pooled block scoring + deterministic `top_k` key mask).
3. **N-gram Hashed Per-Layer Embeddings (PLE)** (`ple_*` + sliced memory-mapped `per_layer_token_embd`).

Every operation below is a fixed composition of existing T2 primitives (`reference::qwen4` / `Array`),
so `Device::Gpu` and `Device::Cpu` produce identical bits on every run, and reverse-mode autodiff
(`value_and_grad` / `LoraTrainer`) differentiates through the continuous paths automatically.

---

## 1. Multi-stream Low-Rank Hyper-Connections (`H_c > 1`, low rank `R_hc >= 1`)

Let `D` be `hidden_size`, `H_c` be `hyper_connection.count`, `D_hc = H_c * D`, and `dt` be the
activation dtype (`f32` for quantised-embedding GGUF files; `bf16`/`f16`/`f32` for dense checkpoints).
`R_dt(v)` denotes IEEE round-to-nearest-even to `dt`.

### Initial stream state
From token embeddings `e` (`[B, T, D]` in `dt`), the wide residual `res_hc` (`[B, T, H_c, D]`)
starts as `H_c` identical copies: `res_hc[b, t, s, d] = e[b, t, d]` for `s in 0..H_c`.

### Grouped per-stream RMSNorm
Given `x` (`[B, T, H_c, D]` in `dt`) and `w_norm` (`[H_c, D]` in `f32`; stored as `1 + w` in GGUF, or
shifted once at load as `f32(w) + 1.0` in safetensors):
- Each stream vector `x[b, t, s, :]` of length `D` is normalised with the contract's 256-lane `RmsNorm`
  tree and unit gamma `1_D`: `u = rms_norm(x, 1_D, eps)` (`[B, T, H_c, D]`).
- Scaled per stream in `f32` and rounded once to `dt`:
  `grouped_rms_norm(x, w_norm, eps) = R_dt(f32(u) * w_norm)`.

### Pre-layer mixer (`hc_mix`)
Given `res_hc` (`[B, T, H_c, D]`), `w_norm` (`[H_c, D]`), `w_down` (`[R_hc, D_hc]`) or merged
`w_down_inject` (`[R_hc + H_c, D_hc]`), and `w_up` (`[D_hc, R_hc]`):
1. `xn = grouped_rms_norm(res_hc, w_norm, eps).reshape([B, T, D_hc])`.
2. Project and scale by `inv_hc = R_dt(1.0 / H_c as f32)`:
   - With `w_down_inject`: `p = linear(w_down_inject, xn) * inv_hc` (`[B, T, R_hc + H_c]`);
     `lo = p[.., 0..R_hc]`, `inject = p[.., R_hc..R_hc + H_c]`.
   - With separate `w_down` (and optional `w_inject`):
     `lo = linear(w_down, xn) * inv_hc`; `inject = linear(w_inject, xn) * inv_hc` when present, else `None`
     (the final `output_hc` mixer has no `inject`).
3. `lo_act = silu(lo)` (`R_dt(f32(lo) / (1.0 + exp(-f32(lo))))`, single `f32` division matching [FP_CONTRACT_LINEAR_ATTENTION.md](FP_CONTRACT_LINEAR_ATTENTION.md)).
4. `gate = linear(w_up, lo_act)` (`[B, T, D_hc]`).
5. `gated = (xn * R_dt(sigmoid_f32(f32(gate)))).reshape([B, T, H_c, D])`.
6. Collapse streams by a **sequential left fold in ascending stream order** `s = 0, 1, ..., H_c - 1`:
   `acc_0 = gated[.., 0, :]`, `acc_s = acc_{s-1} + gated[.., s, :]`,
   `mixed = acc_{H_c - 1} * inv_hc` (`[B, T, D]`).

### Post-layer combine (`hc_combine`)
Given `res_hc` (`[B, T, H_c, D]`), `block_out` (`[B, T, D]`), and `inject` (`[B, T, H_c]`):
1. `w = (R_dt(sigmoid_f32(f32(inject))) * R_dt(2.0)).reshape([B, T, H_c, 1])` (centred at `1.0` when `inject = 0`).
2. `res_hc' = res_hc + (block_out.reshape([B, T, 1, D]) * w)`.

---

## 2. Gated DeltaNet Output Gate Variant (`LinearGate::Sigmoid`)

Linear-attention layers in `qwen4exp` follow [FP_CONTRACT_LINEAR_ATTENTION.md](FP_CONTRACT_LINEAR_ATTENTION.md)
in every step except step 6's post-recurrence output gate: `qwen4exp` multiplies `rms_norm(y, ssm_norm, eps)`
by `R_dt(sigmoid_f32(f32(z)))` instead of `silu(z)`.

---

## 3. Lightning-Indexer Sparse Attention (QSA)

Parameters: `H_idx = indexer.head_count >= 1`, `D_idx = indexer.key_length >= rotary_dim`,
`K_budget = indexer.top_k >= 1`, and `r = compress_ratio > 1` dividing `K_budget` (`B_top = K_budget / r`).

1. **Raw indexer keys (cached per token):**
   `k_raw_new = f32(linear(indexer.k_proj, cur))` (`[B, T, D_idx]`, `f32`).
   In cached generation, `k_raw` concatenates with previously cached rows to `[B, T_k, D_idx]`
   (`T_k = offset + T`), tracking the attention KV cache cell for cell.
2. **Block pooling (`N_pool = T_k / r` complete blocks):**
   - If `N_pool == 0` (`T_k < r`), every position `j <= offset + i` lies in query `i`'s incomplete tail,
     so the QSA mask reduces to the standard causal mask (`0.0` for `j <= offset + i`, `-inf` for `j > offset + i`).
   - If `N_pool > 0`, block `b in 0..N_pool` covers consecutive keys `[b*r .. (b+1)*r)`:
     a. Sequential left fold over `m = 0, 1, ..., r - 1`:
        `k_mean[b] = (sum_{m=0}^{r-1} k_raw[b*r + m]) * (1.0 / r as f32)` (`f32`).
     b. `k_norm[b] = rms_norm(k_mean[b], f32(indexer.k_norm), eps)` (`f32`).
     c. Rotate the first `rotary_dim` features of `k_norm[b]` with split-half RoPE at block `b`'s first
        member position **`pos = b * r`**, yielding `k_pool[b]` (`[D_idx]`, `f32`).
3. **Indexer queries and rectified head scores:**
   - `q_raw = f32(linear(indexer.q_proj, cur)).reshape([B, T, H_idx, D_idx])`.
   - `q_norm = rms_norm(q_raw, f32(indexer.q_norm), eps).transpose([0, 2, 1, 3])` (`[B, H_idx, T, D_idx]`).
   - Rotate the first `rotary_dim` features of `q_norm` at query positions `offset .. offset + T` -> `q_idx`.
   - Per head dot products `qk = matmul(q_idx, k_pool^T)` (`[B, H_idx, T, N_pool]`, `f32` FMA chain over `D_idx`),
     rectified and scaled by `scale_idx = rsqrt(D_idx as f32)` (`reference::ops::rsqrt`, single rounding from `f64`): `h_s = relu(qk) * scale_idx`.
   - **Sequential left fold across heads** `h = 0, 1, ..., H_idx - 1`: `s_vis = sum_{h=0}^{H_idx-1} h_s[:, h]`.
   - Visibility: for query `i` (`p = offset + i`), `nv(p) = (p + 1) / r` complete blocks are visible;
     `score[b_seq, i, b] = s_vis[b_seq, i, b]` if `b < nv(p)`, else `-inf`.
4. **Deterministic `top_k` selection and attention mask:**
   - `K_sel = min(N_pool, B_top)`. `top_pools = top_k(score, K_sel)` (rank-based `argsort_ranks(-score) < K_sel`, bit-identical to `Prim::TopK` without `MAX_EXPERTS = 4096`: bit-flushed comparison,
     `-0 == +0`, ties to lower block index `b`).
   - Query `i` (`p = offset + i`) retains key `j in 0..T_k` (`sel_mask = +0.0` in `dt`, else `-inf`) iff:
     - `j < nv(p) * r` and block `b = j / r` is in `top_pools[b_seq, i, :]` with `b < nv(p)`, OR
     - `nv(p) * r <= j <= p` (the incomplete causal tail).
5. **Sparse GQA softmax attention:**
   - Main `Q, K, V` are projected, `q_norm`/`k_norm`-normalised, and partial-RoPE rotated exactly as in
     Qwen3.5 (`[query | gate]` per head). In cached mode `K, V` are stored in `KvCacheConfig::store_dt(dt)`
     (`bf16` by default under `f32` activations; [FP_CONTRACT_KV_DTYPE.md](FP_CONTRACT_KV_DTYPE.md)) and
     widened on read.
   - `K, V` repeat `H / H_kv` times per KV head; `scores = (Q @ K^T) * R_dt(1.0 / sqrt(head_dim)) + sel_mask`;
     `probs = softmax(scores, -1)`; `out = probs @ V`; gated by `R_dt(sigmoid_f32(f32(gate)))`, then `o_proj`.

---

## 4. N-gram Hashed Per-Layer Embeddings (PLE)

Parameters on the designated recurrent layer `il` (`ple.layers = [il]`): `N = ple.ngram_size >= 2`,
`G = ple.heads_per_ngram >= 1`, `H_ple = (N - 1) * G`, `D_ple = embedding_length_per_layer_input`
(with `H_ple * D_ple == D`), `K_ple = ple.conv_kernel >= 1`, `eos = ple.eos_token_id`, `multipliers[0..N]` (`u64`),
`head_offsets[0..H_ple]` (`u64`), `head_vocab_sizes[0..H_ple]` (`u64`).

1. **Deterministic 64-bit host N-gram hash:**
   - For each sequence and token position `pos` (using the up to `N - 1` predecessor token IDs stored in
     `KvCache` before the call):
     `ctx[0] = tok[pos] as u64`, `cut = false`; for `s = 1..N`:
     if `!cut && pos >= s`, let `prev = tok[pos - s]`, set `cut = (prev == eos)`, `ctx[s] = (if cut { eos } else { prev }) as u64`;
     else set `cut = true`, `ctx[s] = eos as u64`.
   - For `n = 2..=N`:
     `mixed = wrapping_mul(ctx[0], multipliers[0]) ^ ... ^ wrapping_mul(ctx[n - 1], multipliers[n - 1])` (`u64`);
     for `g = 0..G`, head `h = (n - 2) * G + g` selects row `((mixed % head_vocab_sizes[h]) + head_offsets[h]) as usize`.
2. **Memory-mapped sliced lookup (`per_layer_token_embd`):**
   - Because `per_layer_token_embd.weight` (~160M rows, ~20.3 GiB in `Q8_0`) exceeds `Array`'s `2^32 - 1`
     32-bit word-index bound, the table remains memory-mapped in `FileImage` (not resident as a single GPU
     `Array`) and is **sliced per call** on the host: only the `B * T * H_ple` indexed rows are read,
     dequantised via `reference::gguf::dequant_f32` (scaled by `per_layer_token_embd.scale` in `f32` if
     present), rounded once to `dt`, and uploaded as `ple_emb` (`[B, T, H_ple * D_ple]`).
3. **Layer injection (`build_ple`, before `hc_attn` on layer `il`):**
   - `key = grouped_rms_norm(linear(ple_key, ple_emb).reshape([B, T, H_c, D]), ple_norm_key, eps)`.
   - `value = linear(ple_value, ple_emb)` (`[B, T, D]`).
   - `query = grouped_rms_norm(res_hc, ple_norm_query, eps)` (`[B, T, H_c, D]`).
   - `s = sum_last(key * query, keepdims=true) * R_dt(rsqrt(D as f32))` (`[B, T, H_c, 1]`, `reference::ops::rsqrt`).
   - `mag = sqrt(maximum(abs(s), R_dt(1e-6)))`;
     `sgn = where(s > +0, +1, where(s < +0, -1, +0))` (bit-flushed comparisons);
     `gate = R_dt(sigmoid_f32(f32(sgn * mag)))` (`[B, T, H_c, 1]`).
   - `gated = value.reshape([B, T, 1, D]) * gate` (`[B, T, H_c, D]`).
   - `normed = grouped_rms_norm(gated, ple_norm_conv, eps).reshape([B, T, D_hc])`.
   - **Dilated causal depthwise conv1d** (dilation `N`, history `hist = (K_ple - 1) * N` rows cached in
     `KvCache`, zero-initialised at sequence start):
     `padded = concat([prev_hist, normed], axis=1)` (`[B, hist + T, D_hc]`);
     widened to `f32`, accumulated via sequential left fold in ascending tap order `k = 0, 1, ..., K_ple - 1`, and rounded once via `R_dt`:
     `conv_raw[:, t, c] = R_dt(sum_{k=0}^{K_ple-1} (f32(padded[:, t + k * N, c]) * f32(ple_conv1d[c, k])))`;
     `conv_out = silu(conv_raw).reshape([B, T, H_c, D])`;
     `new_hist = padded[:, T .. T + hist, :]`.
   - `res_hc' = res_hc + (gated + conv_out)`.
