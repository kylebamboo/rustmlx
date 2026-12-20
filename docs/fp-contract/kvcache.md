# FP Contract: KV Cache Modes (`rustmlx::kvcache`)

Part of [FP_CONTRACT.md](../FP_CONTRACT.md).

## KV cache modes (`reference::kvcache` ↔ `kvcache.metal`; `rustmlx::kvcache`)

The KV cache has a default mode and opt-in modes. **Every opt-in mode that drops, quantises or narrows cached keys
is a different model** from the default: its logits are not the default model's logits, and nothing here promises
they are close. Each mode is defined below exactly, so its bits are GPU == CPU (T2) under that mode. Quality
against the default is measured and reported (docs/inference.md, docs/roadmap-history-capabilities.md "Long context (item 3)"), never assumed.
Flash attention over these modes is pinned separately, each combination its own definition (window
blocks over absolute positions; 8-bit only: flash over the dequantised rows, read packed): [FP_CONTRACT_FLASH_KV.md](../FP_CONTRACT_FLASH_KV.md).

Notation: a forward call appends T tokens at positions `offset .. offset + T`; query row i has position
`p = offset + i`. K and V rows are the post-RoPE keys and the values of one KV head, D = head_dim. R = store
then load in the activation dtype dt. Positions are u32: `offset + T ≤ 2^32 - 1`.

**Modes.**

| Mode | Visible keys of query p | Storage per (token, KV head) | Default? |
|---|---|---|---|
| full | `0 ..= p` | D values in the store dtype (below) | yes |
| window W, sinks S | `{j ≤ p : j < S} ∪ {j ≤ p : p - j < W}` | D values in the store dtype | no |
| quantised (bits, G) | as full or window | one packed row (below) | no |

`window` W ≥ 1; `sinks` S ≥ 0 (S > 0 needs a window). Quantisation combines with either. The store
dtype of unquantised rows is dt, except under f32 dt, where it is **bf16 by default** (f32 opt-in;
[FP_CONTRACT_KV_DTYPE.md](../FP_CONTRACT_KV_DTYPE.md): rounded on write, widened exactly on read; an
explicit 16-bit store never with quantisation).

**Positions and RoPE.** A key is rotated once, at write, with its own absolute position, and is never
re-rotated: a key keeps its original RoPE position however far the window has moved. This is the classic
sliding-window semantics. StreamingLLM's variant, which re-positions the cached keys relative to the window
(rotating at read time, so sinks sit at positions 0..S-1 and window keys right after), is a different model
and is **not** implemented.

**Visible set and logical order (window mode).** `V(p) = {j ≤ p : j < S} ∪ {j ≤ p : p - j < W}`. A position
that is both a sink and in the window is counted once. So:
- `|V(p)| ≤ S + W`; while `p < S + W`, `V(p) = {0 ..= p}`, exactly the full model's visible set;
- with `s_vis = min(S, p + 1)` and `w0 = max(S, p + 1 - W)` (taking `p + 1 - W` as 0 when W > p + 1),
  `V(p) = [0, s_vis) ∪ [w0, p]`, the second range empty when `w0 > p`;
- the **logical key order** is ascending position, which is "sinks first, then window keys in position order"
  (every sink position is below every non-sink window position).

**Window-mode attention (the definition).** For query p, with the "Attention" definitions of a score and a
probability:
- `s_j = R(R(R(dot_chain_d(q, k_j)) * R(scale)) + 0)` for `j ∈ V(p)`: the masked-mode score sequence, with
  the `+0` of a visible mask entry (so a score of -0 becomes +0, as in the full model).
- `m` = max over V(p) (flushed selection, as softmax). `sum` = the fixed reduction tree with **key position j in
  tree slot j**: thread `j mod 256` adds the terms `exp_f32(s_j - m)` of its positions in ascending j, then the
  butterflies. This is the tree the full model's masked softmax builds over positions `0 ..= p`, where every
  invisible key adds `exp(-inf - m) = +0` to a non-negative partial (an exact identity); those terms are
  therefore skipped, not computed.
- `p_j = R(div(exp_f32(s_j - m), sum))` for `j ∈ V(p)`.
- `o_d = dot_chain` over `j ∈ V(p)` **in logical order**, from +0, stored once. Invisible keys take no step
  (their values may have been evicted).

Relation to the full model's masked `attention` (the existing `AttnMask` window mode) over the same keys:
- **Decode rows with S = 0 are identical**: for query p over keys `0 ..= p` with `Causal { offset: p, window: W }`,
  the masked full computation has the same scores, max, tree partials (invisible terms are exact +0
  additions), probabilities, and its P·V chain has extra *leading* steps `fma(+0, v_j, +0) = +0`, provided the
  evicted v_j are finite. So the window cache equals the full cache plus a window mask, bit for bit.
- With sinks, the full model's chain would have steps for the keys between the sinks and the window:
  `fma(+0, v, acc)` is `acc` unless `acc = -0` (an FTZ underflow) and v has a clear sign bit, when it is +0.
  Multi-row (prefill) rows of the full model also take *trailing* steps for keys after p (the causal-skip
  correction exists for exactly this). In both cases the only possible difference is the sign of an exactly
  zero output element reached through FTZ.
- Hence with `W ≥ offset + T` and S = 0 the window mode equals the full mode: decode rows bit for bit, prefill
  rows up to that zero-sign corner.

**Physical layout (window mode).** Per layer, K and V are buffers of `S + R` rows, `R = W + C`, C = the most tokens
one forward call writes (`prefill_chunk`, default 512 in window mode). Position j is stored at row j if j < S,
else at row `S + (j - S) mod R`. The buffer grows by doubling from 256 rows up to `S + R`; below that the map is
the identity. (Full mode grows the same way: doubling from 256 rows up to 4096, then by 4096 rows, so a growth step copies at most the cache once per 4096 tokens; capacity never changes a stored value or a result bit.) A call appending positions `P0 .. P0 + T - 1` (T ≤ C) overwrites positions `j - R`, all below
`P0 - W + 1`, the oldest key its first query still sees, because `R ≥ W + T - 1`. So memory is bounded by
`S + W + C` rows per layer for any context length, and evicted rows are reused. The kernels read keys through
this map in logical order (sinks, then the window keys as at most two contiguous ring runs); the map moves bits
only, so the physical layout never changes a result. Forward calls longer than C are split into chunks of C.
The KV-attention op takes any `(S, W, R)` layout but refuses a call of T > 1 query rows unless `R ≥ W + T - 1`
(with a smaller ring the call's own writes would evict keys its first rows see). A grown buffer is written
once: the old rows, the new rows and zero padding as one concatenation (bit copies).

**Schedules (window mode; any schedule must give the bits above).**
- Single query row (decode): three stages as the "Attention" decode schedule, reading keys through the map:
  scores per (key, row), the softmax with position tree slots, P·V chains over the visible keys as at most
  three contiguous storage runs (sinks, ring up to its end, ring from its start). Scratch bound: rows in passes
  under the decode cap ([FP_CONTRACT_ATTENTION_SCRATCH.md](../FP_CONTRACT_ATTENTION_SCRATCH.md)).
- Several query rows (prefill chunks): the call's key range (the sinks, then the first row's window start to
  the last position) is gathered dense (bit copies; dequantised for a quantised cache, which is its
  definition). The dot products are one `matmul` (each output is exactly `R(dot_chain_d)`); a softmax kernel
  applies the score roundings, the max, the position-slot tree and the division per row over that row's
  visible columns and writes +0 at every other column; P·V is one `matmul` over all gathered columns. Its
  extra steps `fma(+0, v, acc)` for a row's invisible columns are identities except that they turn an
  accumulator of -0 into +0 (v with a clear sign bit) and that `0 · inf` is NaN; so a matmul output can
  differ from the definition only when it is a zero or a NaN, and exactly those elements are recomputed as
  the chain over the visible columns (`kv_pv_fix`). The query rows run in blocks whose scores fit a scratch
  budget (128 MiB), each block exactly the rows above over the same gathered columns: rows are independent, so
  the blocking never changes a bit. A quantised cache dequantises only the gathered range.

**Quantised cache.** On write, each (token, KV head) row of D values is quantised in groups of G values
(G divides D; G = 64 is the default and the CLI's, 32 is allowed) with `bits = 8` (4 is an experiment, not a
supported mode). Per group, exactly `reference::quant::quantize`:
- values flushed; `lo` = min, `hi` = max as selections in the order `-0 < +0` (no arithmetic);
- `range = sub(hi, lo)`; `scale = range > 0 ? div(range, 2^bits - 1) : 1`; `s = R(scale)`, `b = R(lo)`;
- `q = clamp(rint(div(sub(v, b), s)), 0, 2^bits - 1)`, a NaN quotient giving 0;
- non-finite: if the group holds a NaN or ±inf, or `range`, `s` or `b` is not finite, then `s = b =` the canonical
  NaN of dt and every `q = 0`, so the group dequantises to NaN (the host `quantize` rejects such input instead).

Packed row (U32 words): `D·bits/32` value words (value k of a word at bits `[k·bits, (k+1)·bits)`, MLX's
packing), then per group the parameters: for f16/bf16 one word `s_bits | b_bits << 16`, for f32 two words `s`,
`b`. For D = 128, G = 64, 8-bit, bf16: 34 words = 136 bytes instead of 256.

Dequantised value `x̂ = R(fma(s, q, b))` (the "Quantised matmul" dequantisation). **Attention is defined over
the dequantised cache**: every attention row is the row the unquantised mode computes with every cached K and V
row, the current call's own rows included, replaced by its dequantised copy. Kernels read the packed rows and
dequantise in registers; the result is the same bits. In full mode, single-query calls run the KV-cache kernels
(for one query at the last position they compute exactly `attention`'s decode row: no trailing keys), and
multi-row calls dequantise rows `0 .. offset + T` to a dense temporary and run `attention` unchanged (every
row is visible to the call; `kvcache::estimate` counts `ceil(512 MiB / layer) + 1` layers' dense
K, V: each lives until eval's next flush).

**Chunked prefill (any mode).** A prompt fed as several forward calls ("chunks") gives, row for row, the
logits of one call over the whole prompt, because every op except attention is row-independent and attention
rows depend only on the cache contents and the query position:
- window and quantised-window modes: exact (each query row has its own visible set; no trailing keys);
- full and quantised-full modes: exact up to the zero-sign corner above (a one-shot row takes trailing masked
  steps that a chunk's last rows do not).
- a chunked call is atomic: if any chunk fails, the cache returns to its state before the call (its length and
  every row still visible from it; in window mode each chunk first copies the visible ring rows it will
  overwrite: at most `W - 1` per layer per call). A one-chunk call is not: the caller evals its rows.

**Not promised.** Closeness of any opt-in mode to the full model; re-positioned (StreamingLLM) keys; paged or
shared caches across sequences (PLAN_NEXT E).

**Evidence:** `rustmlx/tests/kvcache.rs` and the `reference::kvcache` tests: KV quantise GPU == CPU ==
`reference::quant::quantize` (all dtypes, groups 32/64, bits 4/8, ±0, subnormals, constant groups, non-finite
poison); KV attention GPU == CPU == a hand-written reference over the visible set, in every mode and dtype,
single and multi-row, with the ring wrapped many times; window cache == full cache + window mask (decode, S = 0);
window ≥ length == full cache; quantised attention == attention over the dequantised copy; the multi-row schedule == the per-row kernels
(with forced -0 chains and 0 · inf at invisible keys); chunked == one-shot
prefill on synthetic models in every mode; split multi-row blocks == one block; a failed chunked call (a
persistent OOM too) keeps the length and visible rows; a retry equals a fresh run; ring layouts one row too small for a
multi-row call refused; measured growth/rollback-copy peaks == the estimate; bounded live buffers over 10k+ decode steps; the
mutation checks listed there.

