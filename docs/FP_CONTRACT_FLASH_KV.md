# Flash attention over KV cache modes

Part of the floating-point contract ([FP_CONTRACT.md](FP_CONTRACT.md)). It pins flash attention ("Flash
attention (opt-in)" there) over the opt-in KV cache modes ("KV cache modes" there): a sliding window with
sinks, and a quantised cache. **Each combination is its own numerical definition**, GPU == CPU bit for bit
(T2) under that definition. None of them is bit-equal to the exact attention of the same cache mode, and
none is promised to be close to it; closeness is measured and reported, as for flash vs exact today.

Status:

| Combination | Status | Definition |
|---|---|---|
| flash + full cache | implemented | FP_CONTRACT.md "Flash attention" |
| flash + window W, sinks S | **implemented** (stage 1) | [Flash + window](#flash--window-and-sinks) |
| flash + 8-bit quantised full cache | **implemented** (stage 2) | [Flash + quantised](#flash--quantised-cache) |
| flash + window + quantised | written up only; refused | [The triple](#the-triple-flash--window--quantised) |
| flash + 4-bit quantised (any window) | refused (4-bit is an experiment) | none |

`KvCache::attend` refuses a combination that is not implemented with `Error::Unsupported`. Implementing a
stage lifts the refusal for that combination only.

**Measured** (not part of the contract; Qwen3-8B Q4_K_M GGUF, f32 KV, M3 Ultra, `long_context bench`
with 16 decode steps; window 4096 + 4 sinks, chunk 512; 128k with YaRN 4). Prefill / decode tok/s:

| Cache | 8k exact | 8k flash | 32k exact | 32k flash | 128k exact | 128k flash |
|---|---|---|---|---|---|---|
| full | 461 / 32.6 | 394 / 47.9 | 266 / 13.6 | 211 / 31.7 | | |
| window | 406 / 39.1 | 402 / 52.9 | 385 / 39.5 | 378 / 53.1 | 374 / 39.1 | 368 / 52.7 |
| 8-bit (q8) | 445 / 25.9 | 375 / 41.1 | 269 / 9.9 | 197 / 26.6 | | |

Flash + window decodes 1.35x faster than exact window at every length, with the same prefill. Flash + q8
decodes 1.6x (8k) to 2.7x (32k) faster than exact q8; its unchunked prefill is 15-27% slower, as for flash
on the full cache. Memory (KV estimate peak vs measured live peak above the weights):

| Mode | exact: estimate / measured | flash: estimate / measured |
|---|---|---|
| window, any length | 2.223 / 2.063 GB | 1.633 / 1.688 GB |
| q8, 32k | 7.198 / 8.087 GB | 5.741 / 8.087 GB |
| full, 32k | 20.535 / 19.492 GB | 19.616 / 19.495 GB |

Flash has no prefill temporaries (estimate `transient` 0). The measured window and q8 peaks include the
prompt's activations (512-row chunks; the unchunked 32k q8 prompt, whose MLP tensors are about 1.6 GB
each), which the KV estimate does not model, as for exact attention today. The two q8 peaks are
identical to the byte, so that peak is set outside attention, by the prompt's MLP activations, not
by exact's dequantised K/V (about 0.27 GB per layer, not alive at that moment). Needles (`long_context
needle`, wikitext-2): 32k flash + q8, depth 0.1: found; 32k flash + window, depth 0.95 (inside the
window): found; depth 0.1 (outside the 4096-key window): missed, as the window mode defines; 128k flash
+ window (YaRN 4), depth 0.97: found.

Closeness against exact attention of the same KV mode (`eval_ppl`, Qwen3-8B Q4_K_M GGUF, WikiText-2 test,
`n_ctx = 8192`, stride 4096, 4095 scored tokens/chunk; exact full-vocabulary f64 `KL(p_exact || p_flash)` over
unquantised f32 base logits):

| Cache mode | Chunks (tokens) | Exact PPL | Flash PPL | Mean KLD | p99 KLD | Max KLD | Top-1 agree |
|---|---|---|---|---|---|---|---|
| full (f32 KV) | 12 (49,140) | 8.3911 ± 0.1089 | 8.3911 ± 0.1089 | 1.39e-11 | 7.14e-11 | 2.40e-7 | 100.000% |
| window 4096 + 4 sinks (f32 KV) | 12 (49,140) | 8.4767 ± 0.1104 | 8.4767 ± 0.1104 | 1.51e-11 | 4.27e-11 | 4.73e-7 | 100.000% |
| 8-bit (q8) full | 12 (49,140) | 8.3916 ± 0.1089 | 8.3930 ± 0.1089 | 1.62e-4 | 1.20e-3 | 1.32e0 | 99.534% |
| full (bf16 KV default) | 3 (12,285) | 7.9056 ± 0.2005 | 7.9057 ± 0.2005 | 8.05e-6 | 8.23e-5 | 1.01e-2 | 99.910% |
| window 4096 + 4 sinks (bf16 KV default) | 3 (12,285) | 7.9979 ± 0.2045 | 7.9982 ± 0.2045 | 1.01e-5 | 1.14e-4 | 1.59e-3 | 99.845% |

With f32 KV, flash + window matches exact window to the same floating-point reassociation scale (~1e-11 mean
KLD, 100% top-1) as flash full vs exact full. With bf16 KV on GGUF (f32 activations), exact prefill reads the
current call's f32 `K`/`V` before bf16 storage whereas flash reads from the bf16 store (~1e-5 mean KLD). With
q8, flash dequantises on the fly inside the online softmax loop (`R(fma(q, s, b))` per tile) rather than
materialising `KvDequantize` + `KvPvFix` (~1.6e-4 mean KLD, +0.0014 PPL).

Notation as in the two sections above: a forward call appends T tokens at positions `offset .. offset + T`;
query row i has position `p = offset + i`; `V(p) = {j ≤ p : j < S} ∪ {j ≤ p : p − j < W}` is the window
mode's visible set; R = store then load in the activation dtype; B = 32 (block), SEG = 128 (segment).

## Flash + window (and sinks)

### Definition

Per query row at position p (with the row's kv head as in flash attention, GQA included): **flash
attention's steps 1–4 exactly, with key j visible iff `j ∈ V(p)`**, over **absolute key positions**:

- block β holds positions `32β .. 32β + 31`, segment σ holds blocks `4σ .. 4σ + 3` (positions
  `128σ .. 128σ + 127`), both in ascending position order, exactly as in full-cache flash where the key
  index *is* the position;
- lane t of block β is position `32β + t`; a position not in V(p) is a masked key: its score is excluded
  (`s_j = −inf`, its dot product never computed), its lane holds `p_j = exp(−inf − m') = +0` in the
  butterfly sum of step 2.6, and it takes no chain step in 2.8;
- positions above p are masked the same way (as the causal mask does in full-cache flash), so the last
  block/segment is the one holding p;
- scores of visible keys: `s_j = R(R(R(dot_chain_d(q, k_j)) · R(scale)) + (+0))`, flushed (the masked-mode
  sequence; a cache call is always masked);
- steps 2.2 (a block with `m_b = −inf` is skipped) and 3 (a segment with `m = −inf` is skipped) are
  unchanged. So a block or segment containing no position of V(p) changes nothing and is never read.

Equivalently: **flash + window over the window cache is full-cache flash over the unevicted keys `0 ..= p`
with the visibility predicate `j ∈ V(p)`**. The cache's storage (which rows were evicted, where the ring
puts each position) cannot change a bit: every visible position's K/V row holds the bits written for that
position (guaranteed by `R ≥ W + T − 1`, as in exact window mode), and nothing else is read into the result.

### Why absolute positions, not the logical sequence of visible keys

The alternative was to lay the blocks over the l-th visible key (`l = 0 .. |V(p)| − 1`, sinks first, then
the window run). Absolute positions are pinned because:

1. **Decode == prefill and chunked == one-shot hold in both**, since in both a row depends only on p and
   the visible keys; neither choice is better on that axis. But with absolute positions a key's block, lane
   and segment are the same for every query row. Logical indices shift every block boundary by one key per
   query position once the window is full (`w0 = p + 1 − W` moves), so the 8–32 rows of a prefill
   threadgroup would each need their own lane assignment over the shared K/V tile, and consecutive decode
   steps would re-block the whole window.
2. **It reuses the existing definition and its oracle.** With S = 0, flash + window is *bit for bit* the
   existing `flash_attention(q, K, V, Causal { offset, window: W })` over the full keys (whose window mask
   is already absolute-position based and tested). Logical blocks would be a third definition, related to
   nothing implemented.
3. **The ring layout is indifferent.** A block of 32 consecutive positions maps to at most two contiguous
   ring runs (one when it does not cross the ring's end); lanes read row `layout.row(j)`. Logical blocks
   would cross the sink/window gap *and* the ring end, so they are no simpler to read.
4. The cost is at most two partially filled blocks at each edge of each visible run (the sinks' end, the
   window's start, p's block): ≤ 3 blocks of masked lanes per row, against `ceil((S + W) / 32)` blocks of
   work. For W = 4096 that is under 3% of lanes.

### Boundaries (pinned)

- **A block or segment straddling the sink/window gap** (holding sink positions, gap positions and window
  positions) is **one** block or segment: the gap positions in it are masked lanes (−inf score, +0 lane in
  the butterfly sum, no chain step). It is not split, and its partial is not split into "sink part" and
  "window part".
- **Blocks and segments wholly inside the gap** (positions `S .. w0 − 1`, empty while `p < S + W`) are
  skipped by steps 2.2 and 3: they never contribute (their rows may already hold newer positions of the
  ring). Kernels skip the K loads of keys no row of a tile sees and the V loads of blocks none of a
  thread's rows sees; values a tile loads for another row's sake never reach a row that does not see them.
- **Combine order is ascending position**: the sink segments first, then the window's segments, the same
  as the logical key order of the window mode. A segment that holds both is combined once, at its position.
- **The window's first block** (holding `w0`) has masked lanes for positions below `w0`; **the last block**
  (holding p) has masked lanes above p. Positions of the current call above p are masked like any other.
- **The ring's end** is a storage boundary only: a block that wraps reads its lanes from two runs. No block,
  lane or order depends on the ring size R or the buffer's current capacity.
- `V(p)` always contains p (W ≥ 1), so no row is empty: an all-NaN row comes only from NaN/inf in the data.

### Relation to the other modes

- **vs flash on the full cache, S = 0**: `flash_window(S = 0, W)` row p == `flash_attention` with
  `Causal { offset, window: W }` over the full cache, bit for bit, decode and prefill (the cross-oracle).
- **vs flash on the full cache, window ≥ length**: while `p < S + W`, `V(p) = {0 ..= p}`, so the row equals
  full-cache flash (`Causal { offset, window: 0 }`) bit for bit; with `W ≥ offset + T` every row of the
  call does. (Strict equality, unlike exact window vs exact full, which differ by the zero-sign corner of
  trailing masked chain steps: flash takes no masked chain step anywhere.)
- **vs exact window attention**: a different definition (online softmax, p in f32, block butterflies,
  segment combine), as flash vs exact today. Compared for closeness only.
- **Chunked prefill**: exact. A row's bits depend only on p and the K/V bits at V(p), which are the same
  however the prompt is split into calls. **Decode == prefill**: exact, for the same reason.

### Reference and schedules

- Reference: `reference::flash_attention::flash_row_by` (the definition with the visibility as a predicate
  of the position; the `Mask` form is one such predicate) and `reference::kvcache::flash_row` (V(p), keys
  read through `Layout::row`). The CPU stream runs it per row.
- Kernels: the flash decode and prefill kernels unchanged in their op order (`flash_attention.metal`), with
  a row's visible keys as `j < s_vis` or `lo ≤ j ≤ p`, and each key read from its storage row (a chunk's
  rows in threadgroup memory). One node per call (`Prim::KvAttention` with `flash`), any T: no gathered
  temporaries. Segments run: decode dispatches exactly the segments holding a key some row sees (the sink
  segments, then from the first row's window start to the last row's position; `flash::kv_segments`);
  prefill runs, per threadgroup, the sink segments and then its rows' window segments. Both are pure
  functions of (offset, T, S, W); the skipped segments are exactly those step 3 skips for every row.
- Decode vs prefill: the existing static rule (Tq ≤ 4 decode). Calls longer than the window chunk C run as
  chunks, as in exact window mode.
- Memory (`kvcache::estimate`): no prefill temporaries; the decode segment partials over at most
  `ceil(S / 128) + ceil((W + T) / 128) + 1` segments per row, counted as attention buffers.
- Evidence: [below](#evidence-tests-and-mutants).

## Flash + quantised cache

### Definition

**Flash attention over the dequantised cache**: every row of full-cache flash (`Causal { offset, window: 0 }`)
with every cached K and V row, the current call's own rows included, replaced by its dequantised copy,
element k of a row being exactly `reference::kvcache::dequant_at`:

`x̂_k = R(fma(s_g, q_k, b_g))`, `g = k / G`, with `s_g`, `b_g` the group's stored dtype values (f16/bf16: one
word `s | b << 16`; f32: two words) and `q_k` the unsigned code as f32. One fma, rounded once to f32, then
once to the dtype; never `s·q + b` as two roundings, never kept unrounded in f32. A poisoned group (NaN
parameters) dequantises to NaN.

So **flash + quantised == "dequantise, then flash", bit for bit**: the same bits as
`flash_attention(q, deq(K[0 .. offset+T]), deq(V[0 .. offset+T]), Causal { offset, window: 0 })`. (`deq` here is
notation for the oracle; no kernel builds that dense copy, see "Schedules" below.)

**8-bit only.** The combination is defined and accepted for `bits = 8` (G = 32 or 64), the supported
quantised mode. A 4-bit cache (an experiment) with flash attention is **refused** with `Error::Unsupported`
naming the reason ("flash attention needs an 8-bit KV cache; 4-bit is an experiment"), until 4-bit becomes a
supported mode, when it would get the same formula by a reviewed contract change.

### Trailing masked keys (pinned): visible keys only

The exact quantised-full path's multi-row calls run `attention` over the dequantised rows `0 .. offset+T`, so
row i takes trailing chain steps `fma(+0, v_j, acc)` for the call's keys j > p (the zero-sign corner of
"Chunked prefill"). **Flash + quantised takes no such steps: a row's chains and scores cover `{0 ..= p}`
only.** This is flash's own causal handling, not a new rule: in flash a masked key has −inf score, a +0 lane
and no chain step, the same as padding beyond Tk, so "including" the trailing keys of the chunk in the
blocks changes no bit, and chaining them would contradict step 2.8. Consequences:

- multi-row (prefill) rows == the per-row decode computation at the same position, bit for bit, and
  chunked == one-shot exactly (no zero-sign corner, unlike exact quantised-full);
- NaN/inf in a later token's dequantised v (or a poisoned group of a later token in the same call) never
  reaches an earlier row;
- the tests compare every row against full-cache flash over the dequantised prefix `0 ..= p` (equivalently
  over `0 .. offset + T` with the causal mask), never against the exact quantised path.

### Relation to the other modes

- vs flash on an unquantised cache: different (the values differ); closeness only.
- vs exact attention over the quantised cache: different definition; closeness only.

### Schedules (pinned: packed reads only)

- **Both schedules read the packed Q8 rows directly.** Decode (Tq ≤ 4) and prefill (Tq > 4) dequantise each
  K and V element inside their tile loads, exactly as `dequant_at` (unpack the code, load the group's s and b
  as dtype values, `R(fma(s, q, b))`), then run the flash body unchanged. **No dense dequantised temporary**
  is built for any call shape (unlike the exact quantised-full multi-row path).
- Hence `kvcache::estimate` has **no dense-temporary term** for flash + quantised: its memory is the packed
  cache plus flash's own scratch (the decode segment partials), whatever the call length.
- Decode vs prefill is the existing static rule (Tq ≤ 4). The kernels are the flash kernels with a packed
  row reader (`RxFlQ8` in `flash_attention.metal`, kernels `flash_{decode,prefill}_q8_*`): a run of 4, 8 or
  16 consecutive values (never crossing a group) loads the group's (s, b) once.

### Reference and evidence

`dequantize_row` for every row, then the flash definition (`reference::kvcache::flash_row`; that composition
*is* the reference). The CPU stream runs it (dequantising the stored rows, counted in `estimate`'s CPU
attention buffers). Evidence: [below](#evidence-tests-and-mutants).

## The triple: flash + window + quantised

**Not implemented; refused.** Its definition would be the composition of the two above, with no new
choice: flash + window (absolute-position blocks over V(p), the boundaries above) with every visible K/V row
replaced by its dequantised copy. Dequantisation is per element and the ring map moves packed rows' bits, so
it equals "dequantise the visible rows, then flash + window", and its oracle is the stage-1 oracle over
dequantised rows.

**Cost.** A fourth key-source instantiation (ring map × packed rows) of the same kernel bodies, plus the
cross-product of the stage 1 and 2 tests (ring wraps × poisoned groups × GQA × dtypes). Cheap if stages 1 and 2
share a key-source abstraction; otherwise a separate kernel to maintain.

**Benefit (expected, to be measured).** The window cache is already bounded by `S + W + C` rows per layer.
Q8 stores 136 instead of 256 bytes per (token, KV head) at D 128 bf16, so for a 36-layer, 8-KV-head,
D-128 model with W = 4096, C = 512 the cache drops from about 680 MB to 360 MB. Decode reads at most
`S + W` keys, where attention is a small share of decode time at W ≤ 8k (flash vs exact is +10% at 2k
context: PERFORMANCE.md "Flash attention (opt-in)"), so Q8's halved KV traffic is expected to gain a few percent
at most there, minus the dequantisation ALU.

**Triggers.** Implement it only if a measurement shows one of:
- a target workload with a large window (W ≥ 32k) where flash + window attention is ≥ 20% of decode time
  and flash + Q8 (stage 2) cut that share measurably at the same context;
- a memory budget the window cache breaks (e.g. long windows on a 16 GB machine, or several sequences)
  that Q8 fixes;
- a user request for the combination with flash (exact window + Q8 remains available meanwhile).

## Head dims above 256

Flash takes D ≤ 512 (`flash::MAX_D`) in every cache mode: full, window + sinks, 8-bit. The definition
does not depend on D (FP_CONTRACT.md "Flash attention": one dot chain over the D dims per key, one
value chain per dim), so D 257..512 has no rules of its own; only the schedules are wider.

- Decode: thread t owns dims t + 128c, c < DC, with DC = 1, 2, 4 for D ≤ 128, 256, 512 (kernels
  `flash_decode{,_q8}_r{1,2,4,8}_d4_{dt}`); the threadgroup q tile is 128 · DC floats per row.
- Prefill: 8 rows per threadgroup (`RX_FT_R_WIDE`, 256 threads) over one 128-key chunk per segment
  (`RX_FT_KC_WIDE`; kernels `flash_prefill{,_q8}_r8_t256_d4_{dt}`). A 16-row q tile of 512 dims would
  fill the 32 KiB of threadgroup memory alone. Any tile gives the same bits.
- Callers: `KvCache` runs flash at every D ≤ 512 when flash is asked for (earlier builds ran
  D > 256 as exact), so Gemma 4's 512-dim global layers run flash in flash mode. A
  `try_fast_flash_attention` call the T1 kernels do not take falls back to T2 flash at every D ≤ 512,
  which is what the CPU stream computes (earlier builds used exact attention there for D > 256: GPU
  != CPU).

**Measured** (not part of the contract; `bench_flash 16 2 N --d=512`, bf16, H 16, Hkv 2, GPU µs,
min / median; M3 Ultra shared with other jobs, load average 50 to 70 during the runs):

| Call | exact | flash |
|---|---|---|
| decode, Tk 8192 | 809.9 / 836.8 | 159.0 / 168.1 |
| decode, Tk 32768 | 3039.0 / 3234.2 | 609.5 / 639.4 |
| 2048-row prefill chunk at depth 8192 (Tk 10240) | 81428 / 81851 | 174808 / 177308 |
| 2048-row prefill chunk at depth 32768 (Tk 34816) | 308628 / 317911 | 633285 / 643601 |

Decode is about 5x faster than exact. Prefill chunks take 2.15x as long as exact, the same ratio as
D 256 with the 16-row tile (93891 vs 42750 µs at depth 8192): 3.5 TFLOP/s against exact's 7.4.

## Evidence: tests and mutants

Tests: `rustmlx/tests/flash_kv/` (`main.rs`: window; `q8.rs`; `wide.rs`: D above 256; `models.rs`) unless
named otherwise.

**Exactness oracles (host references).**
- Flash + window: an independent hand-written oracle of the steps above (absolute blocks,
  `Layout::is_visible`, positions read through `Layout::row` from a ring-wrapped store); both streams
  equal it. Cross-oracles: S = 0 equals `flash_attention` with `Causal { offset, window: W }` over the
  unevicted keys; `W ≥ offset + T` equals full-cache flash.
- Flash + quantised: the same oracle over rows dequantised by the test's own dequantiser; both streams
  equal it and `kv_dequantize` then `flash_attention`.

**Invariants tested.**
- GPU == CPU == oracle in f32/f16/bf16 on layouts (S, W, R) = (0, 37, 53), (5, 37, 53), (5, 30, -),
  (31, 33, -), (32, 128, 200), (33, 127, 160), (133, 129, 170), (1, 1, 1), (3, 1, 9), (0, 500, -) at
  positions up to 5000 (rings wrapped many times; gaps straddling blocks and segments, inside one block, and
  empty), decode (1 to 4 rows) and prefill (6 to 40 rows), H/Hkv 1, 2, 4, 8, D 32, 64, 128, 256; flash + Q8
  at groups 32 and 64. D above 256 (`wide.rs`): window + sinks at D 300, 384, 512 on six of those
  layouts, every dtype, with the S = 0 cross-oracle at D 512; Q8 at D 512, groups 32 and 64, decode and
  prefill, == the oracle and == dequantise then flash; the window and tile oracle mutants and the Q8
  dequantisation mutants detected at D 512. `flash_attention.rs` covers the full cache at D 257 to 512
  and the T1 fallback; `gemma4/flash.rs`: a Gemma 4 model with 264-dim global layers in flash mode
  builds one `FlashAttention` node per layer, GPU == CPU over a prefill and decode steps.
- Decode rows == prefill rows at the same positions (both modes); 2500 single-row steps on a ring of 53
  rows (S 5, W 37), every step against the oracle (GPU every step, CPU every fifth).
- Model level (a tiny Qwen3): GPU == CPU and one call == calls of 1, 5, 7, 32, 33, 128 tokens (every
  prompt longer than the largest split), each with its configured chunk C: window 8 + 2 sinks (C 4) and
  1 + 1 (C 3) on 160 tokens, 40 + 3 (C 16) and 129 + 33 (C 64) on 300, the 8-bit full cache unchunked on
  300 and with C 16 on 160; a covering window == the full cache.
- Non-finite data: inf/NaN in gap keys of processed blocks never reach a row, and a later token's NaN
  value (or poisoned group) reaches only the rows that see it, in both schedules; a visible NaN key makes
  its rows NaN; scores up to about 1e30 stay finite.
- Segment selection: decode's rule (`flash::kv_segments`) == the segments holding a visible key (unit
  test); skipping == running every segment (`kvcache::flash_every_segment_for_tests`): window decode
  and prefill, and 8-bit prefill tiles whose rows end before the call's last segment (8-bit decode sees
  every segment up to its row: nothing to skip); the reference's sink-and-window walk == every segment
  (`reference::kvcache`).
- Refusals, at model level (in `KvCache::attend`, before any schedule runs): 4-bit in 1-, 4- and
  9-token calls, unchunked and in chunks of 4; window + quantised.
- Memory (`kv_memory.rs`): the estimate's formula for both modes; measured, a call builds one
  `KvAttention` node per layer and no `KvDequantize`, `KvSoftmaxDots`, `KvPvFix`, `Attention`,
  `FlashAttention` or `Concat` node; a 64-row call's peak is within the estimate's prefill
  temporaries (none) plus a 48 MiB activation allowance (no dense or gathered K/V); a one-row call's
  peak is its decode partials over the dispatched segments (64 for q8, 34 for the window at position
  8100; the estimate bounds them) plus under 1 MiB.

**Oracle mutants** (each detected on every case listed for it, `oracle_mutants_are_detected`,
`flash_q8_visible_keys_poison_and_mutants`; a window case counts as detected when its 1-row or its
17-row call changes):

| Mutant | Detected on |
|---|---|
| blocks over the logical visible sequence | S = 0 ring; S 5 with a gap |
| a block straddling the gap split into two | S 5, W 30, p 40 (block 0: sinks, gap and window) |
| a sink dropped (`j < S − 1`); an extra sink (`j ≤ S`) | S 5, W 37, ring |
| window edge `p − j ≤ W` | S 0 ring |
| window edge `p − j < W − 1` | S 0 and S 5 rings |
| window segments combined before the sink segments | S 133, W 129 |
| chain steps for gap keys of processed blocks | inf in a gap key's v |
| trailing keys of the call chained (exact-Q8 style) | NaN in the call's last token's v |
| ring map without the sink offset (`j mod R`) | S 5 ring |
| blocks and segments reversed; block 16 / 64; segment 256; rescale after the chain; `l·α + σ` rounded twice | window: S 133, W 129 (p 2000) and S 5, W 300 (p 1000); q8 (f32): each of the 1-, 4- and 17-row calls |
| Q8 scale/bias swapped; group index of 32-value groups for G 64 | bf16 and f32 rows |
| dequantise as `s·q + b`: f32 rows (for f16/bf16 it equals the fma: a 16-bit scale times an 8-bit code is exact in f32, an equivalent mutant) | f32 rows |
| no dtype rounding of the dequantised value (16-bit rows; the identity in f32) | bf16 rows |

**Kernel and host mutants, run by hand** (`flash_attention.metal`, `flash.rs`; each made `flash_kv/` fail):
the ring map without the sink offset; prefill skipping the sink segments; decode's dispatched segment x
taken as segment x (no sink/window map); the sinks dropped from a row's visible keys; the decode and the
prefill row tables holding positions instead of storage rows; the "every key of the block visible"
shortcut widened by a block, at either end (killed once the last block of the non-finite test is whole);
the Q8 reader's scale/bias swapped, group index of 32 in `run` and in `at`, `s·q + b`, and no dtype
rounding; the 8-bit-only check dropped; the every-segment knob's prefill path cut short (it is live).
D above 256 ([MUTATION.md](MUTATION.md), "Flash attention above D 256"): the decode q tile 256 wide at
DC 4; decode chains for dims t + 128 (c & 1); decode's store skipping dims ≥ 256; the prefill q tile
loading dims ≥ 256 as 0; DC 2 kernels selected for D 257..512. Each made `flash_attention.rs` and
`flash_kv/wide.rs` fail.

**Not tested (yet).** The −0 corner of a chained trailing key (the NaN case above covers chained trailing
keys); a flash-specific autodiff test (the KV cache prims refuse gradients as a whole).

**Measurements**: speed, memory, needles, and `eval_ppl` KL closeness against each exact counterpart are
reported under "Status" above (reported, not gated).
