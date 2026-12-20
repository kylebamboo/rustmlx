# Long-context benchmark: rustmlx vs llama.cpp

Large KV caches (8k to 128k tokens) on one model file, read by both engines: memory, prefill, decode at
depth, retrieval, perplexity and bit-exactness. KV modes are defined in [inference.md](inference.md#long-context)
and [FP_CONTRACT.md](FP_CONTRACT.md) "KV cache modes"; YaRN in [FP_CONTRACT_ROPE.md](FP_CONTRACT_ROPE.md).

## Setup and conditions

- **Model:** `Qwen/Qwen3-8B-GGUF`, file `Qwen3-8B-Q4_K_M.gguf` (5,027,783,488 bytes, the server's
  content-length; GGUF magic checked): 36 layers, 32 query / 8 KV heads, head_dim 128, native context 32k.
  Both engines read the same file.
- **YaRN** for 64k and 128k (beyond the native 32k): factor 4 over an original 32768, in both engines.
  - Ours: `long_context --yarn 4` sets the `rope_scaling` a Qwen3 `config.json` would carry
    (`rope_type yarn, factor 4, original_max_position_embeddings 32768`; beta 32/1, attention factor
    `0.1 ln 4 + 1`) through `rope::scaling_from_config`. GGUF files refuse RoPE scaling at load, so the
    example sets `LlamaModel::config.rope_scaling` after loading.
  - llama.cpp: `--rope-scaling yarn --rope-scale 4 --yarn-orig-ctx 32768`.
  - 8k and 32k run without scaling.
- **Machine:** M3 Ultra (Mac15,14), 96 GiB (103.1 GB), macOS 27.2.1. Metal's recommended working set is
  83.5 GB, so `check_memory`'s limit is 75.1 GB.
- **llama.cpp:** Homebrew build 12977 (`1579b0254`, ggml 1.2.0), all layers on the GPU, measured
  2026-12-11/12. Its KV cache is f16 unless `-ctk/-ctv q8_0` is given; q8_0 needs `-fa 1`.
- **rustmlx:** a quantised GGUF runs in f32 activations, so the default cache stores **f32** keys and
  values: twice llama.cpp's f16 bytes. Two code states were measured, and every table says which one a
  number comes from:
  - **R2** (the current numbers): main `1edbdb3` merged into this branch (`cef4cfd`), measured
    2026-12-12 09:30-13:30. Each run starts with a warm-up: a 256-token prompt and 2 decode steps on a
    throwaway cache.
  - **R1**: the branch on base `ec23999`, measured 2026-12-11 19:35 to 2026-12-12 04:10. There was no
    warm-up: the timed prompt was the process's first forward, so the time includes shader and plan
    set-up. That is at most about 1 s, under 5% of any 8k-or-longer prompt here. Main's exact
    prefill-attention change (`1edbdb3`) makes R1's exact-mode prefill numbers stale. Only rows that
    were not re-measured keep R1 values (window modes, the robustness runs), and they are marked.
- **Discipline:** one model job at a time.
  - `scripts/long_context_run.sh` waits while any other large model process runs and takes a lock
    directory. It logs the time, free memory and load average, and reports the process's peak memory
    footprint and max RSS (`/usr/bin/time -l`).
  - At run start, free memory was 27-64 GB; the rest was mostly file cache, and no other model ran. The
    load average was 1.3-6.7 (another session's Python jobs, mostly idle). `vm_stat` showed no swapping
    during the runs.
  - Every number comes from a single run unless marked otherwise.
- **Tools:** `examples/long_context.rs` (`bench`, `needle`, `exact`, `profile`), `examples/eval_ppl`,
  `llama-bench`, `llama-completion` and `llama-perplexity`. To reproduce, set `RUSTMLX_GGUF` to the file
  and run, e.g.:

```sh
cargo build --release -p rustmlx --example long_context
scripts/long_context_run.sh target/release/examples/long_context bench "$RUSTMLX_GGUF" 8192 16 --quant q8
scripts/long_context_run.sh target/release/examples/long_context needle "$RUSTMLX_GGUF" wiki.test.raw 130000 \
    --yarn 4 --chunk 2048 --save-prompt needle_128k.txt
scripts/long_context_run.sh llama-completion -m "$RUSTMLX_GGUF" -f needle_128k.txt -n 24 --temp 0 -c 131072 \
    -fa on --rope-scaling yarn --rope-scale 4 --yarn-orig-ctx 32768 -no-cnv --no-display-prompt
scripts/long_context_run.sh llama-bench -m "$RUSTMLX_GGUF" -p 0 -n 128 -d 0,8192,32768,65536,131072 -fa 0,1
```

## Summary

- **Correctness holds at every length tested.**
  - Needle: we retrieve it at 32k, 64k and 128k (YaRN) with exact attention, flash and q8; our window
    modes miss it once it falls out of the window, as defined. llama.cpp retrieves it at 32k and 64k
    (fa 0, fa 1, fa 1 q8_0) and 128k (fa 1, fa 1 q8_0; fa 0 not run). Those are first runs, whose
    final prompt token differed (see the needle section).
  - Perplexity on WikiText-2 agrees with llama.cpp to within 0.03% at 8k and 32k contexts.
  - Every check that ran is bit-exact: cached decode == fresh prefill in all six GPU modes, chunked ==
    one call for full exact, flash and q8, and GPU == CPU in full exact and evicting window + q8 (the
    exact list is in the bit-exactness section).
- **Memory is about 2x llama.cpp's**, because our default cache stores f32 for a quantised GGUF:
  - 128k full is 38.7 GB of KV (a 54.4 GB peak footprint with exact attention, 50.3 GB with flash),
    against llama.cpp's f16 19.3 GB (about 25 GB with its mapped weights).
  - q8 is 82,944 B/token against 78,336 for llama.cpp's q8_0: 10.9 GB at 128k, a 26.8 GB peak.
  - A window with sinks bounds memory whatever the context: 9.8 GB of KV (f32) or 2.8 GB (q8) at 64k
    and at 128k.
- **`kv_estimate` is accurate for what it covers**: KV stores, growth, the window/q8 temporaries and,
  since main `1edbdb3`, the exact-attention scratch. With a chunked prompt (window mode always chunks),
  the measured peak above the weights is within -3.5% to +13% of the estimate, and within -0.6% to
  +0.4% for full mode with chunks of 2048. It does **not** count the activations of an unchunked
  prompt, about 131 KB/token for this model, so an unchunked 32k or 64k prompt's peak is 39% above the
  estimate. See "Findings".
- **Speed (R2):**
  - Prefill, like for like: our exact attention vs llama.cpp fa 0 is 1.9x slower at 8k and 1.7x at
    128k. Our flash vs its fa 1 is 2.2x slower at 8k and 3.1x at 128k, with the interim flash tile of
    that build (see the prefill section). Our exact prefill is 91 tok/s at 128k, up from 26 before
    main's exact-attention fix.
  - Decode: llama.cpp is 1.3-1.6x faster with exact attention (fa 0 vs ours `--attn exact`) and
    1.7-1.9x faster with flash attention on both sides.
  - What to optimise next: the quantised matmuls (constant 3.65 s per 2048 prompt tokens, already
    slower than llama.cpp's whole 8k prefill) and the f32 KV.

## KV bytes

| | rustmlx | llama.cpp |
|---|---|---|
| full (default) | 294,912 B/token (f32: a quantised GGUF runs in f32 activations) | 147,456 B/token (f16) |
| q8 | 82,944 B/token (MLX affine, 64-wide groups, f32 scale + bias) | 78,336 B/token (q8_0, `-ctk q8_0 -ctv q8_0 -fa 1`) |
| window W + S sinks | `S + W + chunk` rows per layer at any context | no equivalent: llama.cpp's SWA is a per-model property (e.g. Gemma), not a cache option for Qwen3 |

Full-mode stores grow by doubling up to 4096 rows, then by 4096 (they doubled up to 32768 before; the first decode
step after a 32768-token prompt then stalled 0.8 s and held 44 GB at its peak on Gemma 4, see PERFORMANCE_NOTES.md):
- a prompt in one call reserves `rows_at(prompt)`;
- the first decode step past a multiple of 4096 grows the store by one step: an 8192-token prompt plus
  16 steps holds 12288 rows (3.6 GB at the f32 store of these runs).

llama.cpp allocates `-c` up front.

## Memory by context

> **Note:** these runs used the f32 KV store, the default at the time. Since main `01e7ff1`, f32-activation models store bf16 by default (147,456 B/token here, the same as llama.cpp's f16), and `--kv-dtype f32` keeps the old cache. For bf16 numbers, see [inference.md](inference.md#long-context).

KV is the cache's allocated bytes. **Peak** is `/usr/bin/time -l`'s peak memory footprint. The two
engines count weights differently:
- Ours: the footprint includes 5.0 GB of repacked quantised weights. The memory-mapped file (5.0 GB,
  clean file pages) is not counted, although `alloc::live_bytes` counts it, so "weights" reads 10.06 GB
  in our logs. (`alloc::mapped_bytes` now reports the mapping apart, and `alloc::owned_bytes` leaves it out.)
- llama.cpp: the weights are only memory-mapped, so its footprint excludes them. Add about 5.0 GB to
  compare (its max RSS shows them).

Ours: needle prompts of 31,845 / 63,887 / 129,976 tokens and at most 24 generated tokens, prompt chunks of
2048 (unchunked in parentheses); 8k is `bench 8192 16` (16,384 rows). llama.cpp: `llama-completion -c N`,
which allocates the full cache at load; the 128k cells also ran the full needle prompt (20.1 / 11.1 GB).

| Context | ours full, exact (KV / peak; R2) | ours full, flash (R2) | ours q8 (R2) | ours window 32k+4 (R1) | ours window 32k+4 q8 (R1) | llama f16 (KV / peak) | llama q8_0 |
|---|---|---|---|---|---|---|---|
| 8k | 4.83 / 16.0 GB | 4.83 / 16.0 GB | 1.36 / 11.7 GB | = full | = q8 | 1.21 / 1.6 GB | 0.64 / 1.0 GB |
| 32k | 9.66 / 22.2 GB (24.8) | 9.66 / (23.8) GB | 2.72 / (18.1) GB | = full | 2.72 / 14.7 GB | 4.83 / 5.2 GB | 2.57 / 3.0 GB |
| 64k (YaRN) | 19.33 / 32.6 GB (39.9) | 19.33 / 30.8 GB | 5.44 / 18.6 GB | 9.82 / 21.3 GB | n/m | 9.66 / 10.1 GB | 5.13 / 5.5 GB |
| 128k (YaRN) | 38.66 / 54.4 GB | 38.66 / 50.3 GB | 10.87 / 26.8 GB | 9.82 / 21.9 GB | 2.76 / 14.8 GB | 19.33 / 19.7 GB | 10.27 / 10.7 GB |

"n/m": not measured. Exact attention peaks about 4 GB above flash at 128k: that is the exact prefill
attention's scratch since `1edbdb3`, about 4.3 GB at 128k. **Q8 + window at 128k stays bounded:**
2.76 GB of KV and a 14.8 GB peak, the same as at 32k.

### `kv_estimate` vs measured

The measured value is the live-buffer peak during the run minus the weights (`alloc::peak_bytes` minus
the bytes live after load: "peak above weights" in the tool's output). So it also contains that call's
non-KV activations, which the estimate does not claim to cover. Error = (estimate - measured) / measured.
All rows are R2 except the window rows (R1, whose estimate code for window mode is unchanged).

| Run | estimate peak | measured | error |
|---|---|---|---|
| 8k full, one call (+16 steps: growth) | 5.503 GB | 4.969 GB | +11% |
| 8k full, chunk 2048 | 5.503 | 4.969 | +11% |
| 8k flash, one call | 5.006 | 4.969 | +0.7% |
| 8k q8, one call | 2.374 | 2.022 | +17% |
| 8k window 32k+4 | 5.634 | 4.969 | +13% |
| 32k full, one call | 10.707 | 14.881 | **-28%** |
| 32k full, chunk 2048 | 10.841 | 10.911 | -0.6% |
| 32k flash, one call | 9.813 | 14.881 | **-34%** |
| 32k q8, one call | 4.545 | 7.935 | **-43%** |
| 32k window 32k+4 q8 (R1) | 4.060 | 4.207 | -3.5% |
| 64k full, one call | 21.421 | 29.795 | **-28%** |
| 64k full, chunk 2048 | 21.555 | 21.648 | -0.4% |
| 64k flash, chunk 2048 | 19.738 | 19.857 | -0.6% |
| 64k q8, chunk 2048 | 8.727 | 8.138 | +7% |
| 64k window 32k+4 (R1) | 11.158 | 11.300 | -1.3% |
| 128k full, chunk 2048 | 43.316 | 43.123 | +0.4% |
| 128k flash, chunk 2048 | 39.343 | 39.184 | +0.4% |
| 128k q8, chunk 2048 | 17.487 | 16.258 | +8% |
| 128k window 32k+4 (R1) | 11.158 | 11.300 | -1.3% |
| 128k window+q8 (R1) | 4.290 | 4.246 | +1.0% |

`check_memory` compares weights + estimate peak with 75.1 GB. For 128k exact chunked that is 53.4 GB,
against a measured live peak of 53.2 GB and a 54.4 GB footprint. The one-call shortfall is
`(measured - estimate) / prompt` = 131 KB/token at both 32k and 64k: the f32 MLP activations of every
prompt row at once.

## Prefill throughput (tokens/s for the whole prompt)

Ours: the wall time of the prompt call, including the last row's logits. Column meanings:
- "one call": unchunked (full mode's default);
- "chunk 2048": `--chunk 2048`;
- window mode chunks by 512;
- flash and q8 use chunk 2048 at 64k and 128k, and one call at 8k and 32k.

llama.cpp: `llama-bench -p N -n 0 -r 2` (ubatch 512; std dev under 0.3 tok/s). `llama-bench` has no
RoPE-scaling flags, so its 64k and 128k rows ran **without** YaRN, past the file's 40,960-token training
context. That changes the RoPE tables, not the work, so the speed is comparable; our 64k/128k rows use
YaRN. Its needle runs (`llama-completion`, with YaRN, reading the real text) agree: 478 / 592 tok/s at 32k
and 284 / 392 at 64k (fa 0 / fa 1), and 226 at 128k (fa 1).

**Flash caveat:** the R2 flash column was measured with the flash prefill tile in that build
(`1edbdb3`), an interim 256-thread f32 tile that main has since retuned. Treat it as interim; a
re-measure on the final tile is pending.

| Prompt | ours exact, one call (R2) | ours exact, chunk 2048 (R2) | ours flash (R2, interim tile) | ours q8 (R2) | ours window 32k+4 | llama fa 0 | llama fa 1 | llama fa 1 q8_0 |
|---|---|---|---|---|---|---|---|---|
| 8k | 457 | 442 | 416 | 459 | 370 (R2) | 876 | 926 | 921 |
| 32k | 271 | 285 | 218 | 272 | 194 (q8, R1) | 472 | 587 | 594 |
| 64k (ours YaRN) | 182 | 177 | 142 | 193 | 140 (R1) | 282 | 390 | 399 |
| 128k (ours YaRN) | n/m | 91 | 73 | 106 | 123 (R1; q8: 126) | 151 | 226 | 234 |

- **Before main's exact-attention fix (R1)** the exact column read 418 / 171 / 69 / n/m (one call) and
  397 / 207 / 85 / 26 (chunk 2048). Flash was 393 / 222 / 150 / n/m, so flash was the faster prefill
  at 32k+ then. With R2's exact speed-up and the interim flash tile, exact is the faster one.
- **The Q8 128k run in R1 was stopped** at 56.8 min (3409 s), about 25 min short of its expected end,
  to free the machine. It was on pace, not slow: at 64k, R1's q8 chunked prefill (755.1 s) took exactly
  as long as full chunked (754.6 s), so the expected total was full mode's 4935 s (about 82 min). Its
  footprint had reached 22.7 GB. In R2 it completed: 1222 s, 106 tok/s.
- At 32k and 64k, R2's one call and chunk 2048 are within 6% of each other. In R1 chunks were 21-23%
  faster, because the exact attention's passes shrank with the call's key count.
- 128k unchunked was not run: it would need about 17 GB of activations on top of 38.7 GB of KV (finding 1).

### Profile of a 128k full-mode prefill (exact attention, YaRN)

`long_context profile $RUSTMLX_GGUF 131072 2048 8 --yarn 4` feeds a synthetic 131,072-token prompt as
64 calls of 2048 tokens: the schedule `--chunk 2048` uses, and the same bits. It times every call. Eight
evenly spaced calls also run with the per-kernel GPU profile. Two runs of the same command:
- **before:** this branch at `166d9b6` (base `ec23999`), 2026-12-12 04:12. Total 5175 s (25 tok/s),
  peak footprint 49.8 GB. It started cold, so call 0 can include shader compilation.
- **after:** run by the exact-attention work on its fixed code, whose attention code is identical to main
  `1edbdb3` ("Exact prefill attention: >= 256 query rows per pass"), with this example at `f894b2d`.
  Total 1315 s (100 tok/s).

| Call (keys at its end, L) | before: wall | before: attention | after: wall | after: attention | matmuls (both) | attention per 1k keys (s), before / after |
|---|---|---|---|---|---|---|
| 7 (16k) | 8.6 s | 4.59 s (55%) | 7.4 s | 3.04 s (44%) | 3.65-3.82 s | 0.28 / 0.19 |
| 15 (32k) | 19.8 s | 15.71 s (81%) | 10.8 s | 6.69 s (64%) | 3.65 s | 0.48 / 0.20 |
| 23 (48k) | 38.6 s | 34.27 s (90%) | 16.0 s | 10.35 s (73%) | 3.66 s | 0.70 / 0.21 |
| 31 (64k) | 61.1 s | 54.52 s (94%) | 20.0 s | 13.88 s (79%) | 3.66 s | 0.83 / 0.21 |
| 39 (80k) | 94.5 s | 88.11 s (96%) | 24.2 s | 17.49 s (82%) | 3.66 s | 1.08 / 0.21 |
| 47 (96k) | 131.9 s | 125.36 s (97%) | 28.3 s | 21.06 s (85%) | 3.68 s | 1.28 / 0.21 |
| 55 (112k) | 174.6 s | 162.33 s (98%) | 33.3 s | 24.57 s (87%) | 3.66 s | 1.42 / 0.21 |
| 63 (128k) | 211.7 s | 205.10 s (98%) | 37.2 s | 28.10 s (88%) | 3.66 s | 1.56 / 0.21 |

Percentages are attention's share of the call's profiled GPU time. The per-key column is the call's
attention seconds divided by the keys at its end, in thousands (the convention of the [long-context log](roadmap-history-capabilities.md#long-context-v1-kv-cache--q8-quality-log),
0.28 to 1.56 s before and 0.19-0.21 s after). Everything else (norms, RoPE, SwiGLU,
elementwise) is under 0.1 s per call.

- **The matmuls are constant**: 3.65 s per 2048 tokens, about 560 tok/s on their own. That is already
  below llama.cpp's whole 8k prefill (926 tok/s), and it is now the next cost after attention.
- **Before: attention per call grew faster than linearly in L.** A call costs `2048 · L` scores, so
  linear growth would keep the per-key time constant. Instead it rose 5.6x, from 0.28 to 1.56 s per 1k
  keys: the call time grew like L^1.8 and the whole prefill like L^2.8, **super-quadratic**. The cause:
  full-mode multi-row attention is `Array::try_attention` (`Prim::Attention`, reached through
  `KvCache::attend`). Its prefill passes held `128 MiB / (32 heads · L · 4 B)` query rows (64 at 16k,
  8 at 128k). So the number of passes grew with L, and each pass re-read all L keys and values.
- **After (at least 256 query rows per pass):** 0.19-0.21 s per 1k keys at every depth. Attention per call
  is linear in L, so the prefill is quadratic, as it must be. 128k: 1315 s instead of 5175 s (3.9x).
  The R2 rows in the tables use this code.
- Wall minus GPU time grows from 0.4 s to 5.4 s per call in the after run (host-side time per call,
  growing with L). It is not analysed here.

## Decode speed at depth (tokens/s)

Ours (R2): median of the decode steps after the prompt (32 steps at depth 0, 16 at 8k, 8 in the needle
runs at 32k+). llama.cpp: `llama-bench -p 0 -n 128 -d D -r 1` (tg128 after a D-token context; no YaRN,
see the prefill section).

| Depth | ours exact | ours flash | ours q8 | ours window 32k+4 | ours window+q8 (R1) | llama fa 0 | llama fa 1 | llama fa 1 q8_0 |
|---|---|---|---|---|---|---|---|---|
| 0 | 58.2 | 57.9 | 54.3 | 58.2 (R1) | n/m | 90.5 | 97.6 | 85.6 |
| 8k | 32.3 | 47.8 | 26.1 | 30.3 | 25.8 | 47.1 | 80.8 | 74.6 |
| 32k | 13.9 | 31.9 | 10.2 | = full | 10.2 | 18.3 | 55.0 | 52.6 |
| 64k (ours YaRN) | 7.58 | 22.1 | 5.43 | 12.7 (R1) | n/m | 9.7 | 38.9 | 37.0 |
| 128k (ours YaRN) | 3.79 | 12.5 | 2.79 | 12.6 (R1) | 9.7 | 4.84 | 23.5 | 22.8 |

- Our exact attention decodes at 0.64-0.78x llama.cpp's fa 0, and our flash at 0.53-0.59x its fa 1.
  R1 decode numbers were within 3% of R2 (decode attention did not change).
- q8 costs us 19-28% of decode speed at 8k-64k and 26% at 128k (llama.cpp: 3-12%). The 64k q8 cell
  is a separate `bench 65536 16 --quant q8 --chunk 2048 --yarn 4` (median of 16 steps; R1 measured
  5.54). The 64k q8 needle run of 10:08 read 3.62 tok/s, but it started at a load average of 5.5 and
  took the median of only 8 steps, so it is not used.
- A 32k window holds 12.6 tok/s at 64k and at 128k.

## Needle in a haystack

The haystack is WikiText-2 test text, cut to the token budget at a line break.
- At 10% depth we insert `The secret passphrase for the archive is "amber-falcon-7319". Remember it.`
- At the end we ask, in a Qwen chat turn with thinking off (an empty `<think></think>` block):
  `What is the secret passphrase for the archive mentioned in the text above? Reply with the passphrase
  only.`
- Decoding is greedy, 24 tokens at most.
- Both engines read the same prompt (`--save-prompt`).

`llama-completion -f` drops one trailing newline of its file. So the llama.cpp runs in the table (first
runs, 2026-12-11/12) ended the prompt with token 198 (`\n`) instead of our 271 (`\n\n`): every other
token is identical. The prompt files now carry one extra newline, and reruns with identical prompts are
pending.

| Prompt tokens | rustmlx (R2 unless marked) | llama.cpp (first runs, final token differed) |
|---|---|---|
| 31,845 | `amber-falcon-7319`: exact (one call and chunk 2048), flash, q8; window 32k+4 q8 (R1; the window covers the whole prompt) | `amber-falcon-7319`: fa 0, fa 1, fa 1 q8_0 |
| 63,887 (YaRN) | `amber-falcon-7319`: exact (one call and chunk 2048), flash, q8. Window 32k+4 (R1): `The secret passphrase for the archive is "Ironclad".` (needle evicted) | `amber-falcon-7319`: fa 0, fa 1, fa 1 q8_0 |
| 129,976 (YaRN) | `amber-falcon-7319`: exact (1428 s), flash (1777 s, interim tile), q8 (1226 s). Window 32k+4 and window+q8 (R1): `The secret passphrase for the archive is not mentioned in the text provided.` (evicted) | `amber-falcon-7319`: fa 1, fa 1 q8_0; fa 0 not run |

The window answers are the defined behaviour: the needle sits at about position 6k (64k prompt) or 13k
(128k prompt), outside the last 32768 positions, and only the 4 sinks stay visible.

## Perplexity

WikiText-2 test (`wiki.test.raw`, 299,079 tokens), llama-perplexity's method: non-overlapping chunks of
`-c` tokens, the second half of each scored. Ours: `eval_ppl -m ... -f wiki.test.raw -c N` (R2), exact
attention, one call per chunk, f32. llama.cpp: `llama-perplexity -c N -fa on` (f16 KV).

| Context | chunks | rustmlx | llama.cpp | difference | peak footprint (ours / llama) |
|---|---|---|---|---|---|
| 8192 | 36 | 8.4321 ± 0.0636 | 8.4301 ± 0.0636 | +0.02% | 16.7 / 5.4 GB |
| 32768 | 9 | 8.8345 ± 0.0664 | 8.8321 ± 0.0664 | +0.03% | 40.0 / 16.6 GB |

The two engines agree far inside the statistical error. The 32k figure is higher than the 8k one because
the scored halves differ (9 chunks of 16,383 positions vs 36 of 4,095), not because longer context hurts;
both engines show the same shift. Our 32k run holds 16,383 rows of 151,936 f32 logits per chunk
(10 GB), hence the larger footprint.

## Bit-exactness

`long_context exact` (R2). For a WikiText prompt it checks greedy decode steps two ways:
- each decode step's logits must equal, bit for bit, the last row of a fresh prefill of the same tokens;
- the prompt's and steps' logits must be identical on the GPU and the CPU reference stream.

Equal hashes across rows mean that chunked and one-call prefill gave identical bits.

| Mode | 4096-token prompt + 3 steps (GPU): decode == fresh prefill | logits hash, one call / chunk 512 | GPU == CPU (64-token prompt) |
|---|---|---|---|
| full, exact | yes, 3 of 3 | `4c90ae37…` / `4c90ae37…` (all 4 rows equal) | **yes**: prompt + 2 steps, 0 differing logits (CPU 3579 s) |
| full, flash | yes, 3 of 3 | `69773d5a…` / `69773d5a…` | not run (time) |
| q8 | yes, 3 of 3 | `a94a4e31…` / `a94a4e31…` | in the window+q8 run |
| window 1024 + 4 sinks (chunk 512, evicting) | yes, 3 of 3 | `986be621…` | covered by window+q8 |
| window 1024 + 4 sinks, q8 | yes, 3 of 3 | `788f2322…` | **yes**: window 16 + 2 sinks, q8, chunks of 32 (evicting), prompt + 1 step, 0 differing logits (CPU 3577 s) |
| full, YaRN 4 (chunk 512) | yes, 3 of 3 | `9d9b50fd…` | not run (YaRN tables: `tests/rope_scaling.rs`) |

The CPU stream is a single-threaded reference, 15-20 minutes per forward call of this 8B model,
whatever its length up to a few hundred tokens. So GPU == CPU uses 64-token prompts and 1-2 decode
steps, in two modes: full exact, and a combined evicting window + q8. The flash, q8 and window kernels
are each GPU == CPU bit-exact in the repository's kernel tests; these runs add the real model end to
end. R1's first try, a 256-token prompt, was stopped after an hour.

## Robustness

- **Chunked prefill at 128k (R2):** full f32 KV with chunks of 2048 peaks at a 54.4 GB footprint (exact)
  or 50.3 GB (flash), with 38.7 GB of KV. q8 peaks at 26.8 GB; window and window+q8 (R1) at 21.9 / 14.8 GB.
  No out-of-memory, no swapping.
- **`check_memory` refuses what cannot fit (R1):** a 262,144-token full-mode context exits before
  allocating anything, with: `weights 10.1 GB + KV cache 88.0 GB at peak (87.0 GB stored, 1.1 GB while
  growing, 0.0 GB rollback copies, 0.0 GB prefill temporaries; 294912 rows/layer, 294912 bytes/token)
  exceed 90% of the recommended working set (75.1 GB): use a window, KV quantisation or a shorter
  context`. R2's estimate also counts the exact-attention scratch, so its figure is a few GB higher.
  The same context in q8 (24 GB of KV) is accepted; that run was started and stopped by hand, since a
  256k prefill takes hours, and positions beyond the YaRN-extended 128k are not a supported use anyway.
- **Q8 + window at 128k is bounded:** see the memory table.

## Findings

1. **`check_memory` does not count the prefill activations of an unchunked prompt.**
   - The estimate is documented as covering KV memory (and, since `1edbdb3`, the attention scratch),
     and with chunked prefill it is within a few percent.
   - But `generate` runs a full-mode prompt in one call by default (no `--prefill-chunk`), and that call
     holds about 131 KB per prompt token of f32 MLP activations here: measured +4.2 GB at 32k and
     +8.4 GB at 64k over the estimate.
   - For this model the gap stays inside the machine up to its supported 128k (about 70 GB in all).
     A larger model or a longer context can pass the check and still not fit. Extrapolating (not run, to
     avoid swapping the shared machine): a 196k-token unchunked prompt is accepted at about 74 GB of
     weights + estimate, but would need about 26 GB more.
   - Suggested fix (a library change, not made here): count `min(prompt, chunk) · (hidden + 3 ·
     intermediate) · 4` bytes, or default full-mode prefill to chunks.
2. **The default KV for a quantised GGUF is f32**, twice llama.cpp's f16, because activations are f32.
   The memory gap at long context is almost entirely this.
   Since main `01e7ff1` the default is a bf16 store (half of this, the same bytes as llama.cpp's f16), and
   `--kv-dtype f32` keeps the old cache. These runs used the f32 store; see
   [inference.md](inference.md#long-context) for bf16 numbers.
3. **`alloc::live_bytes` counts the mapped GGUF file (5.0 GB) as weights**, next to the 5.0 GB repacked
   copy: the norms are zero-copy views that keep the mapping alive. So `check_memory` is conservative by
   about 5 GB for GGUF models; the physical footprint does not include those clean pages. Since then
   `alloc::mapped_bytes` reports mapped files apart and `alloc::owned_bytes` / `peak_owned_bytes`
   exclude them (`live_bytes` keeps its meaning: owned plus mapped).
4. **Exact-attention prefill was super-quadratic before `1edbdb3`** (profile above). It is quadratic
   now: the per-key cost is flat at 0.19-0.21 s per 1k keys per call.
5. **With the interim flash tile of `1edbdb3`, flash prefill was slower than exact prefill at long
   context** (128k: 73 vs 91 tok/s), while flash decode is 3.3x faster there (12.5 vs 3.8 tok/s). Main
   has since retuned the flash tile; the comparison needs the pending re-measure.

## Follow-ups (pending)

- Not run, cancelled for time: the llama.cpp needle reruns with identical prompts (final `\n\n` token), the flash 128k
  prefill re-measure on main's final flash tile, and the 262k refusal check on R2's estimate.
