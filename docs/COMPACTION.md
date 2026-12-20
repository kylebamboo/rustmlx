# KV-cache compaction: measurements and plan

Question: does rustmlx need llama.cpp-style KV-cache defragmentation ("compaction": moving the
live rows forward so the free space is one contiguous region)? This note measures the current
cache first and plans only what the measurements justify. Semantics live in
[FP_CONTRACT.md](FP_CONTRACT.md) "KV cache modes"; code in `crates/rustmlx/src/kvcache.rs` and
`kvcache/{estimate,checkpoint}.rs`.

## Measurements

M3 Ultra (96 GB, 4 GiB buffer-pool cap), main at beae3b9. Shapes are Qwen3-VL-4B: 36 layers,
8 KV heads, head_dim 128, bf16 activations: 2 KiB per (token, store, layer), 147,456 B per token
for K + V over all layers (78,336 B in q8). The long window is W = 32768, S = 4 sinks, chunk
C = 512, so the ring is R = W + C = 33280 rows and a layer's store has S + R = 33284 rows (68.2 MB).
The probes were a throwaway example (not committed); GPU times are the best of 20 runs
(`alloc::gpu_seconds`, or the command buffer's GPU time for raw-Metal prototypes).

**1. The ring has no holes.** By construction (code read, not measured): position j sits at row j
if j < S, otherwise at row `S + (j - S) mod R` (`reference::kvcache::Layout::row`). A call
appending T ≤ C tokens overwrites only positions `j - R`, which are already invisible
(`R ≥ W + T - 1`). Below `S + R` rows the map is the identity, and the buffer only grows. So every
row holds either a live position or one being reused in place. Eviction does not leave a hole: it
is the next write's slot. There is one sequence per cache, nothing is ever removed out of order,
and no API frees a single position. Attention reads the visible keys through the map in logical
order. A decode row reads at most three contiguous storage runs (the sinks, the ring up to its
end, the ring from its start); a multi-row call gathers the call's key range dense. **The
single-sequence cache does not fragment.**

**2. A wrapped ring costs nothing to read.** Decode KV attention, one layer, 32 query heads over
the 33284-row ring, at four query positions:

| Query position | dense bf16 | q8 |
|---|---|---|
| unwrapped (p = S + R - 1: window rows contiguous) | 1.563 / 1.611 ms | 2.059 / 2.051 ms |
| wrapped by 1 row | 1.571 / 1.574 ms | 2.070 / 2.060 ms |
| wrapped mid-ring | 1.564 / 1.569 ms | 2.079 / 2.080 ms |
| wrapped mid-ring + 7 laps | 1.564 / 1.565 ms | 2.073 / 2.077 ms |

(Two runs each.) The differences are within ±2% run-to-run noise. The kernel computes the row map
per key in both cases, and only one key boundary changes. Decode attention is bound by its
sequential P·V chains, not by memory ([long-context log](roadmap-history-capabilities.md#long-context-v1-kv-cache--q8-quality-log)). Whole model (`bench_long`,
W = 8192, 4 sinks, chunk 512, two runs each): context 8300, where the ring has not wrapped,
decodes at 40.8 / 40.6 tok/s with 15.45 / 15.46 ms of attention per token; context 12800, wrapped,
decodes at 40.6 / 40.5 tok/s with 15.45 / 15.69 ms. **Unwrapping ("linearising") the ring would
buy nothing.**

**3. Where memory is actually reserved but not live** (4B, bf16; q8 in parentheses):

| Source | Size | Kind | What compaction could do |
|---|---|---|---|
| Full-mode growth slack: capacity doubles 256 → 4096, then grows in steps of 4096 rows | up to 4095 rows: **0.60 GB (0.32 GB)**. Examples: 8193 tokens reserve 12288 rows (0.60 GB, 33% unused); 32769 → 36864 rows (0.60 GB, 11%); 128k + 16 → 135168 rows (0.60 GB, 3%). (Before the 4096-row step the slack was up to 32767 rows, 4.83 GB.) | resident until the cache is dropped | **shrink** reclaims it |
| Window mode before the ring is full: the same doubling, capped at S + R | e.g. 20000 tokens at W = 32k: 32768 rows, 12768 of them unused (1.88 GB) | resident; filled later if the conversation continues | shrink reclaims it while the cache is idle |
| Capacity left grown by a rolled-back chunked call (rollback restores length and visible rows, not capacity) | a failed call can leave `rows_at(len0 + rows written)` rows. Example: 30k cached + a failed 40k-token full-mode call: 73728 instead of 32768 rows (**6.04 GB**) | resident | shrink reclaims it |
| The ring's chunk margin (C rows of R = W + C) | 512 rows: 75.5 MB (40 MB), 1.5% of the 4.91 GB window cache | resident; needed by any later multi-row call (`R ≥ W + T - 1`) | none worth doing (below) |
| Window-mode prefill temporaries (gathered key range, score and probability blocks) | 809 MB (2 layers × 405 MB) at W = 32k, chunk 512 | transient (released at eval's flush) | none: not cache layout |
| Rollback copies of a later chunked call (`KvUse::MultiTurn`, GPU) | up to W - 1 rows per layer: **4.83 GB**; on the CPU stream the whole starting stores | transient, for one call | none: not cache layout |
| Freed buffers kept by the pool | up to `min(4 GiB, RAM / 16)` | idle; already releasable (`alloc::clear_cache`, `set_max_cached_bytes`) | a shrink must not just move its freed stores into the pool |

**4. Bit-copy bandwidth on the realistic copy.** Linearising one wrapped store (sinks + window =
32772 rows × 8 heads × 128 bf16 = 67.1 MB written, 134 MB moved). The "cold" rows cycle through 16
distinct stores, so the system-level cache cannot hold them; warm repeats of one store reach
1.1-1.2 TB/s, above DRAM bandwidth.

| Copy | GPU ms per store (cold) | GB/s (read + write) |
|---|---|---|
| existing `concatenate` of the three runs (`copy_into_b16`, per-element strided index, 2 B per thread) | 1.045 | 128 |
| existing `contiguous` of one run (`copy_strided_b16`; warm) | 0.836 for 32768 rows | 160 |
| existing `take_rows` with a u32 index per (head, row) (`take_rows_b16`) | 0.251 | 535 |
| existing `take_rows`, rows in random order (multi-sequence slots) | 0.249 | 538 |
| q8 store (34 u32 words per row), `concatenate` (`copy_into_b32`; warm) | 0.297 for 35.7 MB | 240 |
| prototype gather, scalar u16 per thread (= `take_rows`) | 0.248 | 541 |
| prototype gather, `uint4` (8 bf16) per thread, 2D grid (no divide), 256-thread groups | 0.185 | 724 |
| prototype ring gather, row map computed in the kernel (no index buffer), `uint4` | 0.184 | 729 |
| prototype gather, `uint4`, random row order | 0.187 | 718 |
| linear `uint4` copy, no index (ceiling) | 0.184 | 731 |
| full-mode shrink 32768 → 16385 rows, one store: `slice` + `contiguous` / `take_rows` | 0.425 / 0.132 (warm) | 158 / 509 |

The bit-exact outputs of every prototype were compared against the `concatenate` result (all
equal). The warm prototype runs gave the same ranking: `uint4` 1D with divide/modulo 0.119 ms, 2D
grid 0.115-0.120 ms, `u32` 0.134 ms, `u16` 0.232 ms.

What this shows:
- `take_rows` already moves 74% of the bandwidth ceiling, so compacting a whole 4B model
  (72 stores × 67 MB) takes **18 ms**. A dedicated vectorised gather would save 5 ms of that
  (13.3 ms), and a decode step takes 25-76 ms. That is not a clear win.
- A u32 index per 256-byte row costs nothing measurable (0.251 vs 0.248 ms), and random source
  order costs nothing (0.249 ms). **An index sort is not needed.** Each index already moves a whole
  256 B row, so locality is per row, never per element.
- The generic strided copy behind `concatenate` and `contiguous` is 4-5× slower than `take_rows`.
  Compaction does not need it, but it is a separate, T2-neutral speed item (see "Side finding").
- The 26% gap between `take_rows` and the ceiling is the 2-byte element width, not the gather.
  `take_rows` on u32 rows (`take_rows_b32`, cold, same 32772 × 8 rows) runs at the ceiling:
  a 64-word row (a bf16 row's bytes) takes 0.186 ms (720-723 GB/s). A bf16 store gathered as u32
  words would need a bit-reinterpreting view (no such op exists today; it would be a host-side
  view, not a kernel). For 5 ms per whole-model compaction, it is not worth adding now.

**5. Bandwidth-oriented layout ideas.** Each is a pure layout choice: the same layout on both
streams keeps T2.

| Idea | Status | Evidence |
|---|---|---|
| (1) Head-major, contiguous K/V per KV head | **already holds** | stores are row-major `[1, Hkv, rows, E]` (`KvCache` doc; `kv_head_stride` checks it). Each head is one contiguous block of `rows × E` elements, and a position's rows are at `h · rows · E + row · E` |
| (2) Row length a multiple of 16/32/64 B | **holds for dense rows; packed q8 rows are 8-byte aligned only** | dense bf16: D = 128 gives 256 B rows, D = 256 gives 512 B. Q8 with G = 64: D·8/32 value words + D/64 parameter words (one word per group for 16-bit dtypes, `s \| b << 16`; two for f32). D = 128 bf16 gives 32 + 2 = 34 words = **136 B** (8-byte multiple, not 16); D = 256 bf16 gives 68 words = 272 B (16-byte multiple); D = 128 f32 gives 32 + 4 = 36 words = 144 B. Buffers start page-aligned (16 KiB). Padding the 136 B row to 144 B would cost 6% more q8 memory; the copy measurement below shows no reason to |
| (3) Separate K and V planes | **already holds** | each layer is a pair of independent arrays `(K, V)`, each its own buffer |
| (4) Dense prefix after a wrap (gather once per wrap, so attention reads one run) | **no benefit measured** | decode attention: unwrapped 1.563-1.611 ms vs wrapped 1.564-1.574 ms dense, 2.051-2.059 vs 2.060-2.080 ms q8, one layer at W = 32k (§2). Whole model at W = 8k: 40.6-40.8 vs 40.5-40.6 tok/s. Cost of the gather: 0.25 ms per store with `take_rows`, **18 ms per wrap for the 4B** (72 stores), once every R = 33280 tokens, so the cost is negligible too. But it buys nothing, and keeping the prefix dense needs a rotating ring base in the layout contract (see "Not recommended") |
| (5) Q8 scale/bias in a parallel buffer instead of inline | **no benefit measured** | copy: `take_rows` over inline 34-word rows 0.097-0.098 ms (725-734 GB/s) vs the parallel layout (a 32-word value gather plus a 2-word parameter gather) 0.097-0.098 ms (730-737 GB/s), cold, 32772 × 8 rows: equal, both at the ceiling. Attention: q8 decode moves 47% fewer bytes than dense yet takes 2.06 ms vs 1.56 ms, so it is latency-bound (the sequential P·V chain plus in-register dequantisation per step), not bandwidth-bound. Moving where the parameters sit cannot shorten the chain. Not measured directly: a split-parameter variant of `kv_pv_q8` (that needs a kernel change; the evidence above makes it unlikely to pay) |

## Conclusion

**The only useful compaction is shrinking a cache's reserved capacity to its live rows (full
mode's growth slack, a not-yet-full window's, and capacity a rolled-back call grew), and it can be
done with existing ops (`take_rows`), with no new kernel.**

## llama.cpp's defrag benefits, mapped

| llama.cpp benefit (as the notes describe it) | Here, single sequence (now) | With multi-sequence serving (plan E) |
|---|---|---|
| One contiguous free region, so a new batch finds its slots | does not apply: no slot search. A write goes to `row(j)`, and growth is per-layer reallocation | applies: a shared pool with holes left by finished sequences |
| Cheaper allocation | does not apply: allocation is one buffer per layer per growth, amortised by doubling/steps | applies to slot search; block tables (paged) avoid it instead |
| Attention locality / fewer masked cells read | does not apply: attention reads only visible rows, at most three runs, measured at no cost (§2). We never scan a "used range" with holes masked out | depends on the kernel. Ours would read a sequence's rows through its map; 256-byte rows make order irrelevant (random order 538 vs 535 GB/s) |
| Holes from removed or finished sequences | do not exist (one sequence, in-order eviction) | the real use case |
| Memory reclamation | llama.cpp's cache is a fixed `n_ctx`, so defrag frees nothing; ours grows, so **shrink** is the analogue that pays | per-sequence release to the free list |

## Operations

### Recommended: `KvCache::shrink_to_fit()` (milestone 1)

**Semantics.** Each attention layer's K and V stores are replaced by stores of `keep` rows holding
the same bits:
- `keep = len` in full mode;
- `keep = min(len, S + R)` in window mode. Once the ring has wrapped, capacity is already
  `S + R` and the call is a no-op.

Rows `0 .. keep` are copied bit for bit. Rows at or beyond `len` were never read (FP_CONTRACT:
"rows at or beyond the length ... nothing reads those rows before they are rewritten"), so they
are dropped. Positions, the layout `(S, W, R)`, the length and the linear-attention states are
unchanged. In full mode the row map is the identity; in window mode `keep ≤ S + R` rows are
already where the map puts them.

Contract statement (for FP_CONTRACT "KV cache modes", before code): *a shrink is pure bit
movement of the stored rows `0 .. keep` of each layer; every later forward on a shrunk cache gives
the bits it gives on the unshrunk cache.* This is stronger than T2 (GPU == CPU). It holds by
construction: attention never reads a row it did not read before, and every row it reads has the
same bits. GPU == CPU follows from `take_rows` being T2-tested.

**API.**
- `pub fn shrink_to_fit(&mut self) -> Result<usize>` returns the bytes released.
- `pub fn shrink_to(&mut self, rows: usize) -> Result<usize>` keeps headroom; `rows` is clamped
  up to `keep` (never drops a live row) and down to the current capacity.

The next growth follows `rows_at` as before. A shrink to exactly `len` followed by decoding regrows
at once (one full copy), so `shrink_to_fit` is meant for a cache that is parked (between
conversations, a long idle chat, after a rollback), not between decode steps.

**When it runs.** Only on an explicit call. No threshold trigger: the slack is bounded (at most
one growth step, 4.83 GB for the 4B in bf16) and predictable from `rows_at`. An automatic shrink
would fight the growth policy (shrink, then regrow, one full copy each). A front end can call it
after a failed call, or when `capacity() - len` exceeds what it wants to hold; the API gives it
both numbers.

**How (existing ops).** For each layer with stores, view the store as `[Hkv · cap, E]`, gather
`[Hkv · keep]` rows with `take_rows`, using indices `h · cap + r`, and reshape to `[1, Hkv, keep, E]`.
E = D for dense stores; E = row words (U32, the `b32` variant) for quantised ones. `take_rows`
covers b16 and b32 bit carriers, never a float type, so no value is converted. Evaluate layer by
layer and commit each layer's new stores once evaluated. One index buffer (`Hkv · keep` u32,
1 MB at 32k rows) serves every layer of the same capacity. The 4B at 16385 tokens copies 2.42 GB
of live rows: about 36 × 2 × 0.132 ms = 10 ms.

**Accounting.** Peak = the current stores + one layer's new K and V (`2 · Hkv · keep · row bytes`)
+ the index buffer, because the old stores of a committed layer are dropped before the next
layer's copy. Add a `KvEstimate::shrink_peak_bytes` (or a `kvcache::shrink_estimate(dims, len,
cap, cfg)`) and test it against the measured peak, as the growth test does. **The freed stores
must leave the process, not sit in the pool**: otherwise up to 4 GiB of the released bytes stay
resident as idle pooled buffers. Either release them past the pool (a pool-bypass drop on
`Storage`) or shrink the pool back to its size before the call. The return value counts only
bytes that really went back to Metal.

**Rollback and failure.**
- A shrink is its own committed step. It takes `&mut self`, and a chunked `forward` holds the
  cache mutably from `checkpoint` to `rollback`, so a shrink can never run inside a chunked call,
  and no rollback crosses a shrink.
- If a later chunked call fails, rollback restores the post-shrink state. That call's checkpoint
  holds weak handles to the shrunk stores (GPU) or the shrunk stores themselves (CPU window mode),
  exactly as with any other evaluated store.
- If the shrink itself fails part-way (an allocation), the layers already committed keep their
  shrunk stores (same bits) and the rest keep their old ones. The cache stays consistent, because
  each layer's capacity is independent in `attend`: it compares each buffer against `rows_at`.
  `capacity()` then reports the largest layer, not the first.
- There is no need to poison the cache: nothing is half-written, since each new store is evaluated
  before it replaces the old one.

**In-place writes must survive.** A decode step writes its row in place only when the store is
unshared (`Array::donatable`). The committed store must therefore be a standalone evaluated array:
a reshape view whose buffer something else still references would make every later
`write_slice` copy the whole store. The test checks `alloc::in_place_writes()` and constant live
bytes over decode steps after a shrink.

**Hybrid models.** Only attention layers have K and V stores, and only those are shrunk. The
linear layers' states (`KvCache::linear`) are constant size and never touched. Their rollback
coupling is unaffected: the checkpoint holds the states whole, and a shrink cannot be inside a
checkpoint.

### Releasing pool memory: exists

`alloc::clear_cache()` and `alloc::set_max_cached_bytes()` already release idle pooled buffers.
The only new requirement is the one above: a shrink's freed stores bypass the pool. Optionally,
`generate` could print the pooled bytes next to the KV estimate. That is documentation, not
compaction.

### Not recommended

- **Linearise (unwrap the ring into position order).** The measured cost of reading a wrapped ring
  is zero (§2). A linearised ring re-wraps after C tokens unless the layout gains a rotating base,
  which would be a new contract field in every KV kernel. It would not remove the prefill gather
  either: with sinks the range is `[0, S) ∪ [w0, p]`, which is not contiguous.
- **Trim the chunk margin (R = W + C → W + 1 when only decode follows).** It saves 75.5 MB (1.5%),
  needs re-ringing (a permutation of every row, a new R mid-cache), and must be undone before any
  later multi-row call.
- **A threshold-triggered "defrag".** There is no fragmentation metric to threshold on: holes do
  not exist (§1).
- **A dedicated gather kernel.** It would save 5 ms per whole-model compaction (18 → 13 ms), well
  under one decode step, at the cost of a new MSL kernel, a reference twin, bit-exact and mutation
  tests and a `NodeEncoder` binding audit. Revisit only if multi-sequence defrag moves far more
  bytes per step.

### Side finding: the generic bit copy is slow (not compaction)

`copy_into` / `copy_strided` (behind `concatenate`, `write_slice` without donation, and
`contiguous`) run at 128-160 GB/s against `take_rows`' 535 GB/s and a 731 GB/s ceiling. They
compute a 4-D index with a divide and modulo per element and move 2 bytes per thread. They sit on
real paths:
- full-mode growth: the 98304 → 131072-row step copies 14.5 GB at about 130 GB/s, about 0.2 s,
  once per 32768 tokens;
- the window-mode prefill gather: about 2 ms per layer per chunk at W = 32k, ≈ 75 ms of a ≈ 1.4 s
  chunk (≈ 5%);
- the rollback-row saves.

A row-run fast path (when the innermost axis is contiguous in both views, copy `uint4` words per
thread) is a schedule change with identical bits. It belongs to the performance work, with its own
measurement on prefill, and is not part of this plan.

## Kernel design

**Verdict: no new kernel.** `take_rows` (T2-tested in `tests/indexing.rs`, b16 and b32, with
out-of-range indices giving canonical-NaN rows instead of out-of-bounds reads) expresses every copy
this plan needs: a shrink, and later a defrag gather. It reaches 74% of the measured ceiling. One gap to close in milestone 2: that test covers f32, f16 and bf16 tables of finite values only. Add a U32 table (packed q8 rows), plus bf16 rows holding NaN payloads, subnormals and -0, so that "bit copy" is tested and not just assumed.

If a later measurement (multi-sequence defrag, §"Multi-sequence") ever justifies a dedicated
gather, the notes' sketch needs these changes to fit our conventions:
- **Bit carriers, not float types.** Our copies are templated on `ushort` / `uint` (`_b16` /
  `_b32`). The notes' `bfloat*` / `half4` pointers would invite a float load/store; a copy must
  never pass through a float register (NaN payloads, FTZ under `math_mode(safe)`). Vectorise as
  `uint4` (8 bf16, or 4 u32 words of a q8 row). Q8 rows are u32 words, so there is no `uchar`
  variant.
- **Tail.** A dense bf16 row (256 B) and a q8 row (136 B = 34 words) are not both multiples of 16
  bytes. Use `uint4` while `row_bytes % 16 == 0`, else `uint2` / `uint`. Choose the vector width
  per pipeline on the host, not by a per-element branch.
- **No per-element divide/modulo needed.** A 2D grid (x = vector within the row, y = output row)
  measured as fast as the 1D form (0.115-0.120 vs 0.119 ms warm). Integer `/` and `%` are
  contract-neutral anyway (no FP); they only cost time.
- **Coalesced writes, 256-thread groups.** Both are already the case for `take_rows` (output index
  = thread index, `THREADGROUP` = 256).
- **No index sort.** Random row order measured equal to sequential (§4).
- **Rules:** a `reference` twin, a GPU == CPU bit test with mutation checks (off-by-one index,
  swapped runs, a dropped tail), dispatch through `eval::NodeEncoder` with declared buffers, and
  the MSL policy checks (no Metal math library; the prelude pragmas are inherited).

## Multi-sequence future (sketch; depends on plan E / continuous batching)

Only with several sequences sharing one KV pool do holes appear (finished or evicted sequences).
Sketch, to be reconciled with PLAN_NEXT E's paged design before any code:
- **Slot map.** A pool of rows `[Hkv, slots, E]` per layer, an occupancy bitmap / free list, and
  per sequence a position → slot map (u32), either per row or per block of B rows. Paged blocks
  make defrag mostly unnecessary, because any free block serves any sequence.
- **Defrag.** One `take_rows` per layer over the live slots in (sequence, position) order, into a
  new pool: a pure bit copy and a committed step between batches, never inside a call. The peak is
  pool + new pool. If that does not fit, move only the live slots above the first hole
  (`write_slice` per run into the same pool, which needs the in-place donation rules extended to
  a shared pool: PLAN_NEXT E's open point).
- **Trigger.** A fragmentation ratio (free slots inside the used range / used range), or the
  first failed allocation of a contiguous block. Measure first: with paged blocks it may never be
  needed.
- **T2 here.** A sequence's logits must not depend on its slot placement or on the other
  sequences: batched rows == the same sequence alone, bit for bit (PLAN_NEXT exit test E). This
  holds if attention reads a sequence's keys through its map in logical position order and
  reduces with position tree slots, as the window kernels already do. Defrag then moves bits and
  changes only the map, never a result.
- **Dependencies.** A batching API (PLAN_NEXT decision 4), the `KvPool` resource design, and
  batched KV attention over per-sequence maps.

## Milestones

1. **Contract text.** Add the shrink statement above to FP_CONTRACT "KV cache modes", and state
   explicitly that the single-sequence ring has no holes (§1). Test: a property test over random
   (S, W, C, len) that the map `j → row(j)` restricted to the live positions `max(0, len - R) ..
   len` plus the sinks is injective and covers rows `0 .. min(len, S + R)` with no unused row
   below that bound. Mutation checks: a map off by one (`(j - S + 1) mod R`) and a ring of `R - 1`
   rows must fail it.
2. **`shrink_to_fit` / `shrink_to` (existing ops).** Tests:
   - **identity:** for every mode (full, q8 full, window, q8 window, sinks) and both streams,
     prefill, shrink, then decode N steps (and a later chunked call): logits are bit-identical to
     the same run without the shrink. This includes the window-mode no-op after wrapping and a
     window shrink before the ring is full;
   - **GPU == CPU** on the shrunk caches;
   - **memory:** capacity equals `keep`; `bytes()` drops by the predicted amount; the measured
     peak during the shrink is within the new estimate (≤ estimate + a few pages, as the growth
     test); the released bytes leave the pool (`alloc::cached_bytes()` does not grow by them);
   - **in-place writes:** after a shrink, decode steps still write in place
     (`alloc::in_place_writes()` per step unchanged, live bytes constant over 1000 steps);
   - **rollback after a shrink:** a failing chunked call on a shrunk cache leaves length and
     visible rows equal to the post-shrink state, and a retry equals a fresh run
     (`failed_chunked_forward_leaves_the_cache_unchanged`'s pattern);
   - **rollback-grown capacity:** a failed full-mode chunked call that grew the cache, followed by
     a shrink, returns capacity to `rows_at(len)` or below;
   - **hybrid:** on the synthetic Qwen3.5 checkpoint, the linear states are bit-identical before
     and after the shrink, and the identity test above passes;
   - **mutations that must be caught:** gather indices off by one (`h · cap + r + 1`); the head
     stride taken as `keep` instead of `cap`; keeping `len - 1` rows; in window mode, shrinking a
     wrapped ring to `len mod R` rows; committing a view (caught by the in-place test); releasing
     the old stores into the pool (caught by the pool check).
3. **Estimate.** `shrink_peak_bytes` in `kvcache::estimate` (or a separate function), with the
   measured-peak test of milestone 2, and docs/inference.md "Memory" documenting shrink plus the
   pool.
4. **(Separate perf item, optional.)** The row-run fast path for `copy_into` / `copy_strided`:
   bit-identical outputs for every existing copy test and the full model suite, plus measured
   prefill and growth times. It is not part of compaction.
5. **(After plan E.)** Multi-sequence slot map and defrag, gated by a measurement showing that
   fragmentation of a paged pool actually blocks allocation. Exit test: N sequences, defragmented
   mid-run, give logits bit-identical to each sequence run alone.
