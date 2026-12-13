# Attention decode scratch bound

Part of the floating-point contract ([FP_CONTRACT.md](FP_CONTRACT.md), "Attention" and "KV cache modes").
This file pins how the exact attention decode schedules bound their score scratch. Nothing here is a new
numerical definition: every schedule below gives the bits of the "Attention" definition (and of the KV cache
modes' definitions), which stay as they are.

## Scope

- **Covered:** exact attention with `Tq ≤ ATTN_DECODE_MAX_TQ` (4), the decode schedule of `attention.metal`
  (`attn_scores`, `attn_softmax`, `attn_pv`); and the KV-cache attention kernels used by quantised and window
  caches (`kv_scores`, `kv_softmax`, `kv_pv` in `kvcache.metal`).
- **Not covered:** the prefill schedule (already bounded: query rows per pass by `pass_rows`, at most one
  `maxBufferLength` buffer); flash attention (no score scratch, only segment partials); the window cache's
  multi-row blocks (`KV_PREFILL_SCRATCH`, at least one query row, keys bounded by `S + W`).

## Terms

- A **score row** is one (batch, query head, query) row: `r = (b·H + h)·Tq + i`, `0 ≤ r < B·H·Tq`. Its scratch
  is `Tk` scores (the KV kernels: the row's visible-key count, the largest over the call's rows) in the
  activation dtype, whatever the KV store's (FP_CONTRACT_KV_DTYPE.md): `row_bytes = Tk · sizeof(dtype)`.
- **The cap** `cap = min(SCRATCH_CAP, maxBufferLength rounded down to a page)`. `SCRATCH_CAP` = 128 MiB is a
  static rule in `eval.rs` (next to `BATCH_MAX_BYTES`), with the measurement in its comment. It is never tuned at
  run time or selected by the environment; a test-only hook lowers it so that the passes below run at small
  shapes.

## Tier 1: row passes (every case with `row_bytes ≤ cap`)

The score rows run in passes of `n = min(B·H·Tq, ⌊cap / row_bytes⌋)` consecutive rows, in ascending `r`. Each
pass runs the three decode stages unchanged over its rows, with the scratch rows indexed from the pass's first
row; one scratch buffer of `n` rows serves every pass.

Why the bits are identical: in the decode schedule, a row's scores, its softmax (max, tree sum, divide) and its
`D` P·V chains read only that row's query, its KV head's keys and values, and that row's own scratch row. No
operation combines two rows. Splitting the rows into passes therefore moves no term between trees or chains: each
output element is the same sequence of operations on the same values.

With `SCRATCH_CAP` = 128 MiB, decode up to 1M keys never splits: one query of 32 heads over 1M keys in f32 is
128 MiB (at 64 MiB, measured, the split cost 1M-key decode 51%). One score row exceeds the cap only past
33,554,432 keys (f32) or 67,108,864 keys (f16, bf16).

## Tier 2: one row past the cap (`row_bytes > cap`)

**Exact attention** runs the single-pass fused kernel `attention` (attention.metal), which keeps no score
scratch: one threadgroup of 256 threads per row recomputes the scores in three passes over the keys. That kernel
is the key-chunked form of the decode schedule, with chunks of 256 keys (one stride of the reduction tree):

- **Tree alignment.** In the "Reductions" tree, thread `t` folds elements `t, t + 256, t + 512, …` in ascending
  order, then the two 32-lane xor butterflies. A chunk of keys `[c·256, (c+1)·256)` gives thread `t` exactly key
  `c·256 + t`: its next element in that order. Chunk boundaries are multiples of 256 key indices, so every thread
  sees its own elements, in its own order.
- **Max pass.** Each thread carries its running max across the chunks, then the tree max. Max is a selection
  (commutative and associative), so this is exact in any grouping.
- **Sum pass.** Each thread carries its partial `s + exp_f32(s_j − m)` across the chunks, never reset; the
  butterflies run once, after the last chunk. This is the tree of the scratch schedule, term for term.
- **P·V pass.** Per chunk, `p_j = R(exp_f32(s_j − m) / sum)` is computed (a dtype-rounded value, held as f32:
  exact) and each output's f32 accumulator continues its single chain `fma(p_j, v_jd, acc)` in ascending key
  order from +0, across the chunks, stored once at the end. The accumulator never passes through the dtype
  between chunks (that would round it).
- Each pass recomputes the scores with the same inputs and operations, so every pass sees the same score bits
  as the scratch schedule's stored ones (storing an already-rounded score is exact).

Over a 16-bit KV store under f32 activations it runs its mixed instantiation (`attention_f32_kvf16`,
`attention_f32_kvbf16`), which widens K and V exactly where the staged kernels do.

Cost (this regime only): K read three times, V once, and parallelism of one threadgroup per row.

**KV-cache attention** (quantised or window caches) has no fused kernel. A call with one score row past the cap is
refused (`Unsupported`, naming the cap and the visible keys, and pointing to flash attention, which keeps no
score scratch, where flash covers the cache mode) rather than given a new schedule. Any future
key-chunked KV schedule must keep the invariants above, with the tree slot of a key being its **position**
(`j mod 256`, "KV cache modes"), so chunk boundaries fall on positions that are multiples of 256.

## Memory estimate

`kvcache::estimate` counts a decode node's scratch as `bucket(min(B·H·Tq · row_bytes, cap))`: at least every
pass's buffer (in tier 2 nothing is allocated, so it over-counts by up to the cap). `eval::attention_scratch_bound`
is then nondecreasing in `Tk` and in `Tq` across both schedules: the decode bound at `Tq = 4` is at most `min(4·r, cap)` with `r` one
query's rows over all heads, and the prefill bound at `Tq = 5` is at least `min(5·r, cap)` (its block is at
least `min(5·r, maxBufferLength)` and `cap ≤ maxBufferLength`).

## Evidence

`rustmlx/tests/attention_scratch.rs`, under a forced small cap (`alloc::set_attention_scratch_cap`, a
test-only knob): GPU == CPU == the unsplit schedule, with the dispatch count showing which schedule ran, for
caps just below, at and just above one head row and all of a call's rows (one row per pass, several passes, a
partial last pass, the fused kernel); f32, f16, bf16 and f16/bf16 stores under f32; GQA and MQA, batch 2,
causal masks, windows, fully masked rows, NaN and ±inf keys and values, and a P·V chain ending at −0; the fused
kernel over several 256-key blocks and a partial one, and over head-strided K/V views at odd element offsets.
KV-cache attention (dense, 16-bit and q8 stores, full
and wrapped window layouts, with forced query chunks including a partial last one): the same passes, and past the cap the refusal (flash then runs, where it covers
the mode). The measured scratch of a node is one pass's rows, at most the cap. `eval/attention.rs` unit tests
lock the pass rule and sweep `attention_scratch_bound` for monotonicity in `Tq` and `Tk`.

Mutants, each detected: P·V blocks in reverse order; the sum's key stride 255; the sum's tree slots shifted
off the 256-key alignment; the sum partial reset per block; the P·V accumulator restarted per block; `KV::load`
replaced by `T::load` (a missing widen of a 16-bit store) in the score and in the P·V loop; a pass's first row
off by one (exact and KV); a partial query chunk's pass starts over `H·c` rows instead of `H·cc` (KV); the
global row used for the scratch row in `attn_pv` and `kv_pv`.

The KV kernels skip any dispatched row past the call's rows (batch index ≥ B). The mutant that sizes a partial
query chunk's last pass over `H·c` rows instead of `H·cc` only adds such rows, so it is **neutralised by that
guard, not detected** by the bit tests (its outputs are identical). Without the guard it writes past the output
array: `kvcache` unit test `kv_attention_never_writes_past_its_rows` fills the output's page padding with a
sentinel and detects that version.
