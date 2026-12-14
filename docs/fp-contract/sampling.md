# FP Contract: Philox RNG, Sorting & Token Sampling

Part of [FP_CONTRACT.md](../FP_CONTRACT.md).

## Sampling (`reference::random`, `reference::sort` ↔ `random.metal`, `sort.metal`; `rustmlx::random`)
Sampling is integer arithmetic plus exact selections plus graphs of the ops above, so seeded sampling gives
the same tokens on both streams and on every run.

- **Philox-4x32-10** (Salmon, Moraes, Dror, Shaw, "Parallel random numbers: as easy as 1, 2, 3", SC'11;
  the Random123 library). Counter `c = (c0, c1, c2, c3)` and key `k = (k0, k1)` are u32 words. One round:
  `(hi0, lo0) = 0xD2511F53 · c0` and `(hi1, lo1) = 0xCD9E8D57 · c2` (full 64-bit products), then
  `c = (hi1 ^ c1 ^ k0, lo1, hi0 ^ c3 ^ k1, lo0)`. Between rounds the key is bumped (mod 2^32):
  `k0 += 0x9E3779B9`, `k1 += 0xBB67AE85`. Ten rounds, nine bumps. Integer-only, so it is exact on both
  streams. On the GPU the products are `ulong` multiplies, not `mulhi`.
- **Keys are explicit values** (`random::Key`). There is no global RNG state: every random op takes a key,
  and the caller derives new keys.
  - `Key::new(seed: u64)` = `(low 32 bits, high 32 bits)`.
  - `key.split(n)[i]` = words 0 and 1 of `philox(key, (i, 0, 0, 1))`.
  - `key.fold_in(d)` = words 0 and 1 of `philox(key, (d, 0, 0, 2))`.
  - Word 3 of the counter separates the domains: 0 for bits, 1 for split, 2 for fold_in.
- **`bits(key, shape)`** (u32): element `i` in row-major order is word `i mod 4` of
  `philox(key, (i div 4, 0, 0, 0))`. Element counts are below 2^32, so the block counter fits `c0`.
- **`uniform(key, shape)`** (f32, open interval): `u = (2·(b >> 9) + 1) · 2^-24` with `b` from `bits`.
  It keeps the top 23 bits of each word. The odd integer is below 2^24, so converting it is exact, and the
  product with 2^-24 is exact, never subnormal. Range: `{2^-24, 3·2^-24, …, 1 − 2^-24}`, 2^23 equally
  likely values, symmetric (`1 − u` has the same distribution), mean exactly 1/2. Neither 0 nor 1 occurs.
- **`gumbel(key, shape)`** = `neg(log(neg(log(u))))`, using the owned `log_f32` and the sign-bit `neg`.
  For every one of the 2^23 values of `u` the result is finite, in about [−2.8, 16.7]. This is checked
  exhaustively against the reference.
- **`categorical(logits, key)`** over the last axis = `argmax(f32(logits) + gumbel(key, shape(logits)))`
  (Gumbel-max), so every rule follows from `add` and `argmax`:
  - an exact tie of `x + g` goes to the lowest index;
  - `-inf` is never chosen unless the whole row is `-inf`, in which case the result is index 0;
  - `+inf` absorbs the noise, so the first `+inf` is chosen;
  - a row containing NaN returns its first NaN's index. That result is defined but not meaningful: NaN
    logits are a model bug.
  Why Gumbel-max rather than an inverse CDF: it is a graph of existing T2 ops with no new arithmetic
  kernel. It needs no normalisation (no exp, no sum, no division), so no rounding of probabilities or
  cumsum can shift a token boundary. It is elementwise plus one fixed-tree argmax. The cost is one 32-bit
  draw per vocabulary entry, which Philox makes cheap and parallel. `P(i) ∝ exp(x_i)` holds up to the
  2^23-point quantisation of `u`.
- **Sort order (`argsort`, `sort`).** These are stable ascending sorts of a float row (f32, f16 or bf16,
  widened exactly). They compare a u32 key `K(x)` computed by bit manipulation, and break ties by index,
  lower first:
  - subnormals are flushed to a zero of the same sign first;
  - both zeros map to `0x80000000`, so -0 and +0 tie;
  - any NaN maps to `0xFFFFFFFF`: NaN sorts after `+inf`, and all NaNs tie (index order);
  - otherwise a negative value maps to `!bits` and a non-negative one to `bits | 0x80000000`.
  Each position's sort key `(K(x) << 32) | index` is unique, so the sorted order is unique. Any correct
  sorting network gives these bits. The GPU uses a bitonic network padded to a power of two with `!0`:
  global steps for distances of at least 2048 keys, threadgroup-memory passes below that. Padding cannot
  collide, because rows are limited to 2^30 elements (and rows × padded length < 2^32). `argsort`
  returns u32 indices. `sort(x) = gather_last(x, argsort(x))` is a bit move. A descending order is
  `argsort(neg(x))`: largest first, ties still by lower index, NaN still last.
- **`argsort_ranks`** returns `(order, ranks)`, where `ranks[order[j]] = j` (the inverse permutation, a
  scatter of a permutation, so it cannot conflict).
- **`gather_last(x, idx)`**: `x [.., n]`, `idx` u32 `[.., m]` (same leading dims) → `[.., m]`, with
  `out[.., j] = x[.., idx[.., j]]` as a bit move. An index ≥ n gives the dtype's canonical NaN.
- **`cumsum(x, axis)`** is sequential: `acc = +0; for j in order: acc = ops::add(acc, x_j); y_j = R(acc)`.
  The accumulator stays f32 and is never re-rounded to the dtype, and each output is stored once. So the
  first output is `0 + x_0`, which flushes a subnormal x_0 and turns -0 into +0, exactly like `sum`. NaN
  and inf propagate by IEEE addition, and `+inf + -inf` = canonical NaN. The GPU runs one thread per row in
  the same order (no scan tree).
- **`sample(logits, {temperature T, top_k k, top_p p}, key)`** over the last axis is this graph, in this
  order:
  1. Validate: T is finite and ≥ 0, p is in [0, 1] (not NaN), k is any integer (0 means off).
     `x = f32(logits)`.
  2. If T = 0, return `argmax(x)` (greedy; the key is unused).
  3. `x = x / T` (`ops::div`). A tiny T overflows to ±inf; a huge T flushes to ±0, which is uniform.
  4. Filters are active when 1 ≤ k < V or p < 1. Then:
     - `(order, ranks) = argsort_ranks(neg(x))` (descending, lower index first, NaN last).
     - `xs = gather_last(x, order)` (the sorted logits).
     - **top-k**: `xs[j] = -inf` for `j ≥ k`. k = 0 or k ≥ V is off.
     - **top-p** (after top-k):
       - `q = softmax(xs)`, the fixed tree over the sorted row, as Hugging Face computes it;
       - `c = cumsum(q)`, sequential;
       - keep position j iff `e_j < p`, where `e_0 = -inf` and `e_j = c_{j-1}`: the mass strictly before j
         is below p, with no subtraction;
       - otherwise `xs[j] = -inf`.
       Position 0 is always kept, so p = 0 keeps exactly one token (the same as k = 1). p = 1 is off: it
       keeps every token, rather than dropping a tail whose rounded mass reaches 1. If softmax gives NaN
       (a row with NaN or +inf, or all -inf), every `e_j` with j ≥ 1 is NaN and fails `<`, so only
       position 0 is kept.
     - `x = gather_last(xs, ranks)`, which restores vocabulary order with the filtered entries at -inf.
  5. Return `categorical(x, key)`.

  The nucleus order is the order of the logits, not of the rounded probabilities: q is computed in that
  order, so one sort serves both filters. Its tie rule (lower index first) is the stated one. Sampling
  always happens in vocabulary order, so `sample` with every filter off equals `categorical(x / T)`.
- **Generation** (`LlamaModel::generate_sampled`): the token at step s is
  `sample(logits_s, params, key.fold_in(s))`. With T = 0 it equals `generate_greedy` token for token.
- **Not promised:** compatibility with MLX's or JAX's random streams. They use different key derivations
  and different bit-to-float maps.
- **Evidence** (`rustmlx/tests/sampling.rs`, `reference::random` tests, `tests/model.rs`):
  - the Random123 known-answer vectors for philox4x32 at 7 and 10 rounds;
  - GPU == CPU == independent oracle for `bits`, `uniform`, `argsort`, `argsort_ranks`, `sort`,
    `gather_last` and `cumsum`, in three dtypes, on rows around the power-of-two boundaries, with NaN
    payloads, ±inf, ±0, subnormals, ties and all-equal rows;
  - exhaustive finiteness of `gumbel`;
  - `sample` == a host oracle written from this section, on both streams, over temperature extremes,
    k ∈ {0, 1, 2, V−1, V, > V}, p ∈ {0, small, 0.9, 1} and adversarial logits;
  - the exit test: a seeded sampling loop on a synthetic model gives identical tokens on GPU and CPU and
    across runs.

