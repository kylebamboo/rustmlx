# Floating-Point Contract: Extended `llama.cpp`-Order Philox Sampler Chain

Companion to [FP_CONTRACT.md](FP_CONTRACT.md) ("Sampling") and [fp-contract/sampling.md](fp-contract/sampling.md).
Defines the stateful host-unified-memory `reference::sampler` pipeline (`SamplerChainParams`,
`DryBreakers`, `SamplerState`, `sample_token`) used by `rustmlx::random`, `rustmlx generate`, and
`rustmlx serve`.

Because both `Device::Gpu` (`MTLResourceStorageModeShared`) and `Device::Cpu` produce Tier T2
bit-identical `[1, V]` logits and run the exact same `reference::sampler` state machine using
exclusively `reference::ops`, `reference::math` (`exp_f32`, `log_f32`, `LOG2E`), `reference::fp::flush`,
`reference::reduce` (`argmax_row_f32`, `max_row_f32`, `tree`), `reference::norm::softmax_row`,
`reference::sort::sort_key`, and `reference::random` (`philox4x32`, `fold_in`, `uniform_from_bits`,
`gumbel_from_uniform`), **every seeded generation is 0-ULP bit-identical on GPU and CPU** when the
logits themselves are T2: under `ExecMode::Exact`. The production CLIs (`generate`, `serve`, `bench-*`,
`eval-ppl`, `long-context`) default to `ExecMode::Fast`, whose T1 kernels make GPU logits differ from the
CPU's by rounding, so pass `--exact` / `--t2` for end-to-end GPU == CPU token streams (`--cpu` implies
`--exact`). The sampler itself is the same function of its input row in both modes.

---

## 1. Parameters, Validation, and Mirostat v2 Scope

- **Core:**
  - `temperature: f32` (default `0.0` = greedy argmax after Stage 1–2 logit penalties/DRY; finite, `>= 0.0`).
  - `top_k: usize` (default `0` = disabled).
  - `top_p: f32` (default `1.0` = disabled; finite, in `[0.0, 1.0]`).
  - `min_keep: usize` (default `1`; clamped to `.max(1)` whenever stochastic filters run so at least one candidate survives).
- **Stage 1 Penalties:**
  - `repeat_last_n: i32` (default `64`; `0` = disabled, `< 0` = entire `history`).
  - `repeat_penalty: f32` (default `1.0` = disabled; finite, `fp::flush(repeat_penalty) > 0.0`).
  - `frequency_penalty: f32` (default `0.0` = disabled; finite).
  - `presence_penalty: f32` (default `0.0` = disabled; finite).
- **Stage 2 DRY ("Don't Repeat Yourself"):**
  - `dry_multiplier: f32` (default `0.0` = disabled; finite, `>= 0.0`).
  - `dry_base: f32` (default `1.75`; finite, `>= 1.0` when `dry_multiplier > 0.0`).
  - `dry_allowed_length: usize` (default `2`).
  - `dry_penalty_last_n: i32` (default `-1` = entire `history`; `0` = disabled).
  - `dry_sequence_breakers: Vec<String>` (default `["\n", ":", "\"", "*"]`; each entry `<= 40` Unicode scalar values; empty strings ignored).
- **Extended Distribution Filters (`mirostat == 0`):**
  - `top_n_sigma: f32` (default `-1.0`; `<= 0.0` = disabled; finite or `-inf`).
  - `typical_p: f32` (default `1.0` = disabled; finite, `fp::flush(typical_p) > 0.0` and `<= 1.0`).
  - `min_p: f32` (default `0.0` = disabled; finite, in `[0.0, 1.0]`).
  - `xtc_probability: f32` (default `0.0` = disabled; finite, in `[0.0, 1.0]`).
  - `xtc_threshold: f32` (default `0.1`; finite, in `[0.0, 1.0]`; `> 0.5` disables XTC).
- **Mirostat v2:**
  - `mirostat: u8` (`0` = disabled, `2` = Mirostat v2; **`1` (Mirostat v1) and any value not in `{0, 2}` are refused fail-closed (`Err`)**).
  - `mirostat_tau: f32` (default `5.0`; finite, `fp::flush(mirostat_tau) > 0.0` when `mirostat == 2`).
  - `mirostat_eta: f32` (default `0.1`; finite, `>= 0.0` when `mirostat == 2`).
  - `SamplerState::mirostat_mu` is initialised to `ops::mul(2.0, mirostat_tau)` and updated in place on each Mirostat v2 step.

---

## 2. Deterministic Per-Step Philox Subkey Derivation

At decode step `s: u32` (`0, 1, 2, ...`), let the step key be `k_step = root_key.fold_in(s)`
(`philox4x32([s, 0, 0, DOMAIN_FOLD], root_key)[0..2]`).

1. **Final Gumbel-max categorical draw (`mirostat == 0`):**
   Always uses **`k_step` directly**: vocabulary entry `i` uses word `i % 4` of
   `philox4x32([(i / 4) as u32, 0, 0, DOMAIN_BITS], k_step)`.
   **Backward seed-identity invariant:** whenever all extended stages (`repeat_penalty == 1.0`,
   `frequency_penalty == 0.0`, `presence_penalty == 0.0`, `dry_multiplier == 0.0`, `mirostat == 0`,
   `top_n_sigma <= 0.0`, `typical_p == 1.0`, `min_p == 0.0`, `xtc_probability == 0.0`) are at their
   defaults, `sample_token` produces **0-ULP bit-for-bit identical token IDs** to `random::sample`
   (`fp-contract/sampling.md`) at every step `s`.
2. **XTC uniform coin-flip draw:**
   Derived via an isolated `fold_in` domain tag `0x5854_4300` (`"XTC\0"`):
   `k_xtc = fold_in(k_step, 0x5854_4300)`,
   `u_xtc = uniform_from_bits(philox4x32([0, 0, 0, DOMAIN_BITS], k_xtc)[0])`.
   Because `k_xtc` is derived via `DOMAIN_FOLD` (`2`) from `k_step` while `categorical` draws from
   `k_step` in `DOMAIN_BITS` (`0`), enabling or disabling XTC never shifts the Gumbel noise assigned
   to surviving vocabulary indices, and the XTC draw is pinned across versions.
3. **Step index across grammar-forced tokens.** `s` is the number of completion tokens emitted so far
   (`completion_tokens` in `serve`), not the number of `lm_head` evaluations. When grammar masking
   leaves exactly one legal token, `serve` skips sampling for a run of such tokens
   ([FP_CONTRACT_GRAMMAR_MASK.md](FP_CONTRACT_GRAMMAR_MASK.md) §5, forced-token fast-forward), but each
   forced token still counts as one step: it is appended to `state.history` (Stage 1–2 windows), the
   grammar advances on it, `s` advances by one, and under Mirostat v2 `state.mirostat_mu` is updated
   by `ops::add(mu, ops::mul(eta, tau))` (the update a sampled token with surprise 0 would make,
   Stage 4 step 7). The next sampled token therefore uses the same `k_step = fold_in(root, s)`,
   history and `mu` as if every forced token had been sampled from its one-token distribution
   (`crates/rustmlx/src/serve/batch_step.rs`, `serve/radix.rs` `emit_verified_token`).
4. **Mirostat v2 uniform draw:**
   Derived via `fold_in` domain tag `0x4D49_5232` (`"MIR2"`):
   `k_miro2 = fold_in(k_step, 0x4D49_5232)`,
   `u_miro = uniform_from_bits(philox4x32([0, 0, 0, DOMAIN_BITS], k_miro2)[0])`.

---

## 3. Canonical Pipeline Order (Matching `llama.cpp` Default Chain)

Input: 1-D row `logits[0..V]` (`V >= 1`), widened to `f32` and flushed (`x[i] = fp::flush(logits[i])`).
- **`NaN` propagation:** `NaN` entries stay `NaN` through Stages 1–5: at `temperature == 0.0`,
  `argmax_row_f32` returns the lowest `NaN` index; when candidate filters run, `sort_key(-NaN) == u32::MAX`
  places `NaN` candidates last (so `top_k` or `top_p < 1.0` — whose `softmax_row` evaluates to `NaN`,
  keeping only `min_keep` top slots — drops trailing `NaN` entries identically to `fp-contract/sampling.md`),
  and any `NaN` surviving to the final draw returns the lowest surviving `NaN` vocabulary index.

### Stage 1 — Repetition, Frequency, and Presence Penalties

Active iff `repeat_last_n != 0 && (repeat_penalty != 1.0 || frequency_penalty != 0.0 || presence_penalty != 0.0)`
and `!state.history.is_empty()`.

1. Window `W` is the trailing `min(history.len(), eff_n)` tokens of `state.history` (`eff_n = history.len()`
   when `repeat_last_n < 0`, else `repeat_last_n as usize`).
2. Count occurrences `c = count[tok] > 0` for `tok in W` with `(tok as usize) < V`.
3. For each penalized `tok`:
   - `l = if x[tok] <= 0.0 { ops::mul(x[tok], repeat_penalty) } else { ops::div(x[tok], repeat_penalty) }`.
   - `x[tok] = ops::sub(l, ops::add(ops::mul(c as f32, frequency_penalty), presence_penalty))`.

### Stage 2 — DRY ("Don't Repeat Yourself")

- **Vocabulary precomputation (`DryBreakers`):**
  For each non-empty breaker string `b` (`b.chars().count() <= 40`) and token `id in 0..V`:
  let `word` be the UTF-8 decoded piece of `[id]` (`skip_special_tokens = true`).
  - If `word.contains(b)`: mark `id` as a single-token breaker (`tail = []`).
  - Else for each non-empty UTF-8 suffix `word[pos..]` (`0 <= pos < word.len()`, `word.len() - pos < b.len()`) such
    that `b.starts_with(&word[pos..])`, tokenize `&b[word.len() - pos..]` (`add_special = false`); if
    the resulting `tail` has `1 <= tail.len() <= 20`, record `(id, tail)` (deduplicated).
- **Per-step penalty:** Active iff `dry_multiplier > 0.0 && dry_base >= 1.0 && dry_penalty_last_n != 0`.
  1. Window `H` is the trailing `L = min(history.len(), eff_n)` tokens; return if `L <= dry_allowed_length`.
     Define reversed history `rev[k] = H[L - 1 - k]` for `0 <= k < L`.
  2. **Breaker horizon `rep_limit`:** Initialise `rep_limit = L`. For `i in 0..L`:
     - Find largest `seq_len: isize` (`0` if `is_single(rev[i])`, or `tail.len() as isize` for any
       recorded `tail` of `rev[i]` with `tail.len() <= i` and `tail[off] == rev[i - 1 - off]` for all
       `0 <= off < tail.len()`).
     - If found, set `rep_limit = i - (seq_len as usize)` and `break`.
     If `rep_limit < dry_allowed_length`, return.
  3. **Reverse Z-algorithm:** Compute `z[1..L]` on `rev[0..L]` (`z[k]` = longest common prefix of
     `rev[0..L - k]` and `rev[k..L]`). For `k in 1..L`, let `rep = z[k].min(rep_limit)`:
     if `rep >= dry_allowed_length`, update `max_rep[rev[k - 1]] = max_rep[rev[k - 1]].max(rep)`.
  4. **Logit subtraction:** Define `FLOAT_MAX_LOG = 88.722_83_f32`; if `dry_base > 1.000_001`,
     `max_exp = (ops::div(FLOAT_MAX_LOG, log_f32(dry_base))) as usize`, else `max_exp = 0`.
     For each `(tok, rep)` in `max_rep` with `(tok as usize) < V` and `!is_single(tok)`:
     - `exp_n = rep - dry_allowed_length`;
       if `max_exp > 0 && exp_n > max_exp` then `exp_n = max_exp`.
     - `pow = if dry_base == 1.0 || exp_n == 0 { 1.0 } else { exp_f32(ops::mul(exp_n as f32, log_f32(dry_base))) }`.
     - `x[tok] = ops::sub(x[tok], ops::mul(dry_multiplier, pow))`.

### Stage 3 — Greedy Short-Circuit (`temperature == 0.0`)

If `temperature == 0.0`, return `argmax_row_f32(&x)`.

### Stage 4 — Mirostat v2 Branch (`mirostat == 2`)

(Grammar-forced tokens skip this stage but still update `mu`: §2 item 3.)

0. If any entry `x[i]` is `NaN`, return the lowest vocabulary index `i` with `x[i].is_nan()` without
   updating `state.mirostat_mu`.
1. If `temperature != 1.0`, `x[i] = ops::div(x[i], temperature)` for `i in 0..V`.
2. Sort `0..V` descending by `(sort_key(-x[i]), i)` -> `order[0..V]`, `xs[j] = x[order[j]]`.
3. `p = softmax_row(&xs)`.
4. Find first `j in 0..V` where `!(p[j] > 0.0)` or `ops::mul(-log_f32(p[j]), LOG2E) > state.mirostat_mu`
   (if none, `j = V`); set `k = j.clamp(1, V)`.
5. `p_k = softmax_row(&xs[..k])`.
6. Draw `u_miro`; accumulate `acc = ops::add(acc, p_k[j])` from `+0.0` for `j in 0..k` and pick the
   first `idx` with `acc > u_miro` (else `k - 1`).
7. If `p_k[idx] > 0.0`, `surprise = ops::mul(-log_f32(p_k[idx]), LOG2E)` and
   `state.mirostat_mu = ops::sub(state.mirostat_mu, ops::mul(mirostat_eta, ops::sub(surprise, mirostat_tau)))`.
8. Return `order[idx]`.

### Stage 5 — Standard Filter Chain (`mirostat == 0`)

1. **`top_n_sigma` (`top_n_sigma > 0.0`):**
   - Pass 1 over `i in 0..V` where `x[i].is_finite()`: track `max_l` (from `-inf`, `if x[i] > max_l`),
     `sum_f = ops::add(sum_f, x[i])` (from `+0.0`), and `count += 1`.
   - If `count > 1`: `mean = ops::div(sum_f, count as f32)`; Pass 2 over finite `x[i]`:
     `d = ops::sub(x[i], mean)`, `sum_sq = ops::fma(d, d, sum_sq)`;
     `std = ops::sqrt(ops::div(sum_sq, count as f32))`;
     `thresh = ops::sub(max_l, ops::mul(top_n_sigma, std))`;
     for `i in 0..V`, if `x[i] < thresh` set `x[i] = -inf`.
2. **Temperature scaling:** `x[i] = ops::div(x[i], temperature)` for `i in 0..V`.
3. **Candidate sort & filters** (skipped when `!k_on && typical_p >= 1.0 && top_p >= 1.0 && min_p <= 0.0 && (xtc_probability <= 0.0 || xtc_threshold > 0.5)`):
   Let `min_keep = params.min_keep.max(1).min(V)`.
   Sort `0..V` descending by `(sort_key(-x[i]), i)` -> active candidates `cands: Vec<(u32, f32)>`
   retaining entries with `logit != -inf` (including `NaN`, which sorts last under `sort_key`),
   padded from the sorted `-inf` prefix if needed so `cands.len() >= min_keep`.
   - **`top_k` (`1 <= top_k < cands.len()`):** `cands.truncate(top_k.max(min_keep))`.
   - **`typical_p` (`typical_p < 1.0 && cands.len() > min_keep`):**
     - `xs`: logits of `cands`; `p = softmax_row(&xs)`.
     - If `p[0].is_nan()`, `cands.truncate(min_keep)`. Else:
       - Entropy `h`: sequential `j in 0..p.len()`: if `p[j] > 0.0`, `h = ops::add(h, ops::mul(-p[j], log_f32(p[j])))`.
       - Shifted scores `d[j] = if p[j] > 0.0 { ops::sub(-log_f32(p[j]), h).abs() } else { +inf }`.
       - Sort indices `0..p.len()` ascending by `(sort_key(d[j]), j)` (tie-breaking by descending-logit rank `j`, which already breaks ties by ascending token ID).
       - Accumulate `cum = ops::add(cum, p[ord[pos]])` from `+0.0`; let `keep_n` be the smallest `pos + 1 >= min_keep` with `cum > typical_p` (or `p.len()` if never reached).
       - Mark `ord[0..keep_n]` kept and filter `cands` in place (preserving original descending-logit order!).
   - **`top_p` (`top_p < 1.0 && cands.len() > min_keep`):**
     - `xs`: logits of `cands`; `p = softmax_row(&xs)`.
     - Sequential `acc` from `+0.0`: keep index `0` unconditionally (`e_0 = -inf < top_p`), and for `j >= 1` keep while `j < min_keep || prev_acc < top_p` (`prev_acc = c_{j - 1}`).
     - Because `softmax_row(&xs)` over finite prefix `cands` produces identical bits to `softmax_row` over `xs` right-padded with `-inf` to length `V` (`exp_f32(-inf - m) == +0.0` and `ops::add(a, +0.0) == a` in the 256-lane `reduce::tree`), this matches `fp-contract/sampling.md` bit-for-bit!
   - **`min_p` (`min_p > 0.0 && cands.len() > min_keep`):**
     - If `min_p >= 1.0`: keep `j < min_keep || cands[j].1 >= cands[0].1` (ties with max logit survive if `cands[0].1` is finite).
     - Else if `cands[0].1.is_finite()`: `min_logit = ops::add(cands[0].1, log_f32(min_p))`; keep `j < min_keep || cands[j].1 >= min_logit`.
     - Else (`cands[0].1 == +inf` or `-inf`): keep `j < min_keep || cands[j].1 == cands[0].1`.
   - **`XTC` (`xtc_probability > 0.0 && xtc_threshold <= 0.5 && cands.len() >= 2`):**
     - Draw `u_xtc`; if `u_xtc <= xtc_probability`:
       - `xs`: logits of `cands`; `p = softmax_row(&xs)`.
       - Let `above = p.iter().take_while(|&&pj| pj >= xtc_threshold).count()`.
       - If `above >= 2`: let `remove = (above - 1).min(cands.len() - min_keep)`; if `remove > 0`, `cands.drain(0..remove)` (removing all above-threshold tokens except the lowest-ranked above-threshold token!).
4. **Sparse Philox Gumbel-max draw (`k_step`):**
   - Over surviving candidates (or all `i in 0..V` with `x[i] > -inf` when filters were skipped), in ascending vocabulary-index `id` order:
     compute `g = gumbel_from_uniform(uniform_from_bits(philox4x32([id / 4, 0, 0, DOMAIN_BITS], k_step)[(id % 4) as usize]))`
     (caching the 4-word Philox block for `id / 4`) and `score = ops::add(logit, g)`.
   - Pick `(best_score, best_id)` with strict `score > best_score` (lowest `id` wins exact ties; if every candidate has `logit == -inf`, return `0`, matching `fp-contract/sampling.md` line 33).
   - **Pruning (same result, fewer Philox calls).** The implementation first scores the
     maximum-logit candidate `m` (`best_floor = ops::add(x[m], g_m)`), then scans in ascending `id`
     and skips every candidate with `ops::add(logit, GUMBEL_MAX_UPPER) < best_floor`, raising
     `best_floor` whenever a scored candidate beats it. `GUMBEL_MAX_UPPER = 16.7` is a strict upper
     bound on `gumbel_from_uniform(uniform_from_bits(b))` over all `2^23` grid points (maximum
     16.635532, checked exhaustively in `reference::random` tests). Because `ops::add` is monotone, a
     skipped candidate's score satisfies `score <= add(logit, 16.7) < best_floor <= best_score`: it is
     strictly below a score that is actually reached (`m`'s own, or a later better one), so it can
     neither win nor tie, and the returned id is exactly the full scan's. `NaN` logits are never
     skipped (the comparison is false). Code: `reference::sampler` (`gumbel_max_from_max`) and
     `reference::sampler_sparse`.

### GPU fast path for basic parameters

`rustmlx::random::sample_chain` does not read the row back to the host when
`SamplerChainParams::is_basic()` holds (no history-based penalty or DRY, `min_keep <= 1`, `mirostat == 0`,
`top_n_sigma <= 0`, `typical_p >= 1`, `min_p <= 0`, XTC off) and the logits are on `Device::Gpu` with
`V <= kernels::MAX_ROW`: it runs the GPU `random::sample` (temperature, `top_k`, `top_p`;
[fp-contract/sampling.md](fp-contract/sampling.md)) with the same `k_step` and returns its token. By the
seed-identity invariant of §2 item 1 this is the token `sample_token` would return. `serve` also batches
this path across slots without a grammar, `logit_bias` or logprobs (`serve::batch_sample`, one `eval` for all
of them). On `Device::Cpu`, or with any extended stage active, the host chain above runs.
