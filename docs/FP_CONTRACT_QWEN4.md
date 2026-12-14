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
     so the QSA selection reduces to the full causal prefix `J(p) = [0, 1, ..., p]`.
   - If `N_pool > 0`, block `b in 0..N_pool` covers consecutive keys `[b*r .. (b+1)*r)`:
     a. Sequential left fold over `m = 0, 1, ..., r - 1`:
        `k_mean[b] = (sum_{m=0}^{r-1} k_raw[b*r + m]) * (1.0 / r as f32)` (`f32`).
     b. `k_norm[b] = rms_norm(k_mean[b], f32(indexer.k_norm), eps)` (`f32`).
     c. Rotate the first `rotary_dim` features of `k_norm[b]` with split-half RoPE at block `b`'s first
        member position **`pos = b * r`**, yielding `k_pool[b]` (`[D_idx]`, `f32`).
     - **Incremental block caching:** under position-only RoPE schemes (every scheme except
       `Scaling::Dynamic`), `k_pool[b]` depends only on `k_raw[b*r .. (b+1)*r]` and `b * r`. Cached
       generation stores finalized `k_pool` blocks in `KvCache` (`[1, 1, pool_cap, D_idx]`, `f32`) and
       pools/rotates only newly completed blocks `prev_pool_n .. N_pool` (`prev_pool_n = offset / r`;
       `0` blocks on `r - 1` of every `r` single-token decode steps), changing zero bits.
3. **Indexer queries and rectified head scores:**
   - `q_raw = f32(linear(indexer.q_proj, cur)).reshape([B, T, H_idx, D_idx])`.
   - `q_norm = rms_norm(q_raw, f32(indexer.q_norm), eps).transpose([0, 2, 1, 3])` (`[B, H_idx, T, D_idx]`).
   - Rotate the first `rotary_dim` features of `q_norm` at query positions `offset .. offset + T` -> `q_idx`.
   - Per head dot products `qk = matmul(q_idx, k_pool^T)` (`[B, H_idx, T, N_pool]`, `f32` FMA chain over `D_idx`),
     rectified and scaled by `scale_idx = rsqrt(D_idx as f32)` (`reference::ops::rsqrt`, single rounding from `f64`): `h_s = relu(qk) * scale_idx`.
   - **Sequential left fold across heads** `h = 0, 1, ..., H_idx - 1`: `s_vis = sum_{h=0}^{H_idx-1} h_s[:, h]`.
   - Visibility: for query `i` (`p = offset + i`), `nv(p) = (p + 1) / r` complete blocks are visible.
4. **Deterministic `top_k` block selection and ascending key index list `J(p)`:**
   - For query `i` (`p = offset + i`), `kb(p) = min(nv(p), B_top)` visible complete blocks are selected:
     `top_vis = top_k(s_vis[b_seq, i, 0..nv(p)], kb(p))` in **strictly ascending block order**
     `b_0 < b_1 < ... < b_{kb(p) - 1} < nv(p)` (bit-flushed descending value order, `-0 == +0`, ties to
     lower block index `b`, `NaN` last; invisible blocks `b >= nv(p)` are masked to `NaN` so every visible
     block precedes every invisible block).
     - **Static schedule rule (`Prim::QsaSelect`):** block top-k, ascending block->key expansion,
       and causal tail append run entirely on-device (`qsa_attention.metal`) with zero host mask or
       index-table uploads. When `N_pool <= 4096` (`MAX_EXPERTS`, i.e., `T_k <= 16,387` for `r = 4`),
       `qsa_select_small` runs in a single threadgroup dispatch (`O(nv log^2 nv)` in-threadgroup
       bitonic sort + `rx_tg_excl_scan_u32` compaction, shared with `moe_topk`); above `N_pool = 4096`,
       `qsa_select_init_keys` + global 64-bit bitonic sort + `qsa_select_rekey_asc` + `qsa_select_emit_large`
       produces 0-ULP identical `(counts, key_idx)` tensors up to `2^24` blocks.
   - Expanding each selected block `b_u` to `[b_u*r, b_u*r + 1, ..., b_u*r + r - 1]` and appending the
     incomplete causal tail `[nv(p)*r ..= p]` yields the **compacted strictly ascending key list**
     `J(p) = [j_0 < j_1 < ... < j_{M(p) - 1}]` of length `M(p) = kb(p)*r + ((p + 1) - nv(p)*r) <= K_budget + r - 1`.
   - Whenever `N_pool <= B_top` (`T_k < K_budget + r`), `kb(p) == nv(p)` for every query row `i`, so
     `J(p) = [0, 1, ..., p]` reduces identically to standard causal GQA attention.
5. **Gathered sparse GQA softmax attention:**
   - Main `Q, K, V` are projected, `q_norm`/`k_norm`-normalised, and partial-RoPE rotated as in
     Qwen3.5 (`[query | gate]` per head). In cached mode `K, V` are stored in `KvCacheConfig::store_dt(dt)`
     (`bf16` by default under `f32` activations; [FP_CONTRACT_KV_DTYPE.md](FP_CONTRACT_KV_DTYPE.md)).
   - For `N_pool <= B_top`, standard causal GQA attention runs directly over `K[0..T_k], V[0..T_k]`.
   - For `N_pool > B_top`, only the `M(p)` selected rows `K_{J(p)}, V_{J(p)}` are gathered per query in
     ascending `J(p)` order (from the `store_dt` cache buffer before widening to `dt`) and attended over
     compacted width `M(p)`:
     `scores_m = R_dt(dot_chain(head_dim, q_p, K_{j_m})) * R_dt(1.0 / sqrt(head_dim))`,
     `probs = softmax(scores[0..M(p)])`, `out = dot_chain(M(p), probs, V_{J(p)})`, gated by
     `R_dt(sigmoid_f32(f32(gate)))`, then `o_proj`.
   - **Static schedule rule (`Prim::QsaAttention`):** in cached inference (`head_dim <= 256`), indirect
     indexed QSA attention (`qsa_attention.metal`: 3-D `qsa_scores` with simdgroup-coalesced `kt[8][32][17]`
     16-column K-sector staging -> `qsa_softmax` -> 32-lane `simd_shuffle` `qsa_pv` with 16-way unrolled V
     prefetching, adaptively slicing `G = H / Hkv` across `tg.z` to keep `>= 64` score TGs and `>= 512`
     32-lane PV TGs without materialising `TakeRows` copies) computes the exact compacted `0..M(p)`
     chains above directly in 3 dispatches per query pass; in uncached forward (`value_and_grad` / training),
     tiled `sparse_gqa_attention_gathered` pads trailing slots `M(p) .. M_tile_max` with `scores = -inf`
     (`exp(-inf - max) = +0.0`) and `V = -0.0`. Because `+0.0` is the exact IEEE-754 RNE identity for
     `>= +0.0` `softmax` tree lanes and `(+0.0) * (-0.0) = -0.0` is the universal IEEE-754 RNE additive
     identity (`(-0.0) + acc == acc`), `Prim::QsaAttention`, tiled multi-query prefill, uncached full
     forward, and single-token decode are 0-ULP bit-identical.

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

---

## 5. Multi-Token Prediction Head (`blk.N.nextn`, Lossless Speculative Draft)

When `{arch}.nextn_predict_layers == 1` and the `blk.N.nextn.*` tensors (`N = num_layers`) are
present in a `qwen4exp` GGUF checkpoint, block `N` defines a single-layer QSA + `SparseMoe`
Multi-Token Prediction (MTP) draft head predicting token $t_{p+2}$ from main-decoder stream state
`res_hc_{N-1}[p]` (`[B, T, H_c, D]`) and shifted token $t_{p+1}$ (`[B, T]`):

1. **Stream and Embedding Normalisation + Per-Stream Projection (`eh_proj`):**
   - `h_norm = grouped_rms_norm(res_hc_prev, nextn.hnorm, eps)` (`[B, T, H_c, D]`).
   - `e_norm = rms_norm(embed(tok_next), nextn.enorm, eps).reshape([B, T, 1, D]).broadcast_to([B, T, H_c, D])`.
   - `eh_in = concat([e_norm, h_norm], axis = -1)` (`[B, T, H_c, 2 * D]`).
   - `res_mtp_0 = linear(nextn.eh_proj, eh_in)` (`[B, T, H_c, D]`).
2. **MTP Decoder Block (`blk.N`, RoPE positions `offset .. offset + T`):**
   - Applies `hc_mix` (`blk.N.hc_attn_*`) -> QSA attention (`blk.N.attn_*` + `blk.N.indexer.*`) ->
     `hc_combine`, then `hc_mix` (`blk.N.hc_ffn_*`) -> `SparseMoe` (`blk.N.ffn_*`) -> `hc_combine`,
     yielding `res_mtp` (`[B, T, H_c, D]`), which also serves as `res_hc_prev` when chaining
     $K \ge 2$ autoregressive MTP draft steps.
3. **MTP Output Mixer and Shared LM Head:**
   - `(h_mtp, _) = hc_mix(res_mtp, nextn.hc_head_norm, nextn.hc_head_down, nextn.hc_head_up)` (`[B, T, D]`).
   - `draft_logits = lm_head(h_mtp)` (`[B, T, V]`, sharing the main decoder's `output.weight` / tied embeddings).
4. **0-ULP Lossless Speculative Verification:**
   - Every operation in steps 1–3 is a fixed composition of Tier T2 primitives (`Device::Gpu == Device::Cpu` 0-ULP).
   - During prompt prefill and post-verify KV advances (`Qwen4MtpHead::populate_state_only`), only the
     1-layer indexer (`QsaIndexer::record_keys_only`) and attention K/V weight rows (`Projections::forward_from(1)`)
     are evaluated (`0-ULP` identical cache state to `forward_step`), skipping `yq`/`gate`, `QsaSelect`,
     `QsaAttention`, `o_proj`, and `blk.N`'s `SparseMoe` FFN.
   - During generation (`rustmlx serve`, `generate --mtp`), MTP draft tokens $[d_1, \dots, d_K]$
     (optionally constrained via zero-allocation `GrammarDraftProbe` + deterministic forced-token
     lookahead in `Qwen4MtpHead::propose_draft_with_grammar`) are verified in one batched main-decoder
     call `cache.forward_speculative(model, &[t_L, d_1, ...])` using the exact target sampler
     (`sample_chain` + committed `GrammarSession`) at each row $i$ and zero-reforward O(1)
     `truncate_speculative` / `Qwen4MtpState::truncate` rollback on mismatch. By Tier T2 `M`-invariance
     and causal masking, accepted tokens and sampler states are **0-ULP bit-identical** to single-token
     non-speculative decoding.
