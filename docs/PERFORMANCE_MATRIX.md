# Performance matrix: rustmlx vs llama.cpp (M3 Ultra, 96 GB)

A repeatable benchmark matrix of rustmlx against llama.cpp on the same GGUF files, with the baseline of main
`4c7528f` (before the Q4_K weight-layout and fusion work) and a second set of rows for main `071e971`
("after") on the Q4_K models. The kernel tuning log and older A/B measurements stay in
[PERFORMANCE.md](PERFORMANCE.md); long-context depth sweeps are in
[LONG_CONTEXT_BENCH.md](LONG_CONTEXT_BENCH.md).

Per-quantisation-type matrix (Qwen3-8B Q4_K_M to Q8_0, Muse 1.5 Q4_0 / Q6_K / Q8_0, gpt-oss MXFP4) with quality: [QUANT_MATRIX.md](QUANT_MATRIX.md).

## What is measured, and how

- **Prefill:** tokens per second for a 512-token and a 4096-token prompt (one forward pass over a fresh cache).
- **Decode:** 256 greedy tokens after 64, 8192 and 32768 tokens of context (tokens divided by total time of
  the 256 single-token steps, the quantity `llama-bench` reports as `tg`).
- **Peak footprint:** `peak memory footprint` of `/usr/bin/time -l` for the whole run of one engine (it includes
  the 32k K/V cache). llama.cpp memory-maps the weights and Metal wires them outside this counter, so its figure
  is far smaller than the real resident size: compare **rustmlx footprint minus weights** with llama.cpp's
  only loosely, and use `top`/`vm_stat` for the true totals.
- **Load time:** rustmlx: GGUF open plus model load. llama.cpp: wall time of a 1-token `llama-bench` run
  (model load plus Metal set-up), so it is an upper bound.
- **Runs:** 3 repetitions per cell, **median** with (min-max) in the table. Every rustmlx process warms the GPU
  clock with about 1 s of decode dispatches before the first timed run (a cold GPU reads about half speed on
  sparse dispatches); `llama-bench` does its own warm-up run.
- **Same inputs:** both sides process synthetic token ids of the same lengths (no tokenizer, greedy). The
  values do not change the speed of a dense model; MoE routing differs a little between the two prompts, so
  MoE cells are comparable but not identical work.

### Flags used by each side

| | rustmlx (`examples/bench_matrix`) | llama.cpp (`llama-bench`, upstream master `8f3abef`) |
|---|---|---|
| attention | `--attn flash` (Qwen4: `exact`, flash is refused for its sparse QSA attention) | `-fa 1` |
| K/V type | f16 (`--kv-dtype f16`; the rustmlx default on a GGUF model is bf16) | `-ctk f16 -ctv f16` |
| prefill batch | `--chunk 2048` (one forward over up to 2048 rows) | `-b 2048 -ub 512`; also run with `-ub 2048`, and the table uses the faster of the two |
| layers on GPU | all | `-ngl 99` |
| threads | not applicable (GPU) | default (20); the work is GPU-bound |
| depth | context prefilled in the same process, then decoded | `-d 64,8192,32768 -p 0 -n 256` |

### Machine state

Apple M3 Ultra, 96 GB, macOS 27.3, measured 2026-12-19 between 08:40 and 13:00. The GPU was **not idle in the
strict sense**: several agents shared the machine through a `mkdir` lock (`BENCH_LOCK_DIR`) that serialises
big-model runs, but compilation, small-model runs and the desktop (Chrome, WindowServer) were not excluded.
The 1-minute load average at the end of each batch was 3 to 27 (stored in each result JSON). Before every
batch the driver waits for the lock, for free memory of at least model size plus 15 GB (3 GB for Mistral
Small 4) and for any other model process above 10% CPU to leave. Treat ratios as accurate to roughly
+-10%; the (min-max) range is printed so noisy cells can be seen (for example Qwen4 pp512, whose first
repetition includes shader compilation, and Muse 1.5 decode at 64 tokens, which varied between 19 and 24.5
tok/s on the baseline). Different engines ran at different times, so a ratio mixes machine states.

## Reproduce

```sh
cargo build --release -p rustmlx --example bench_matrix --bin rustmlx
cmake --build <llama.cpp build dir> --target llama-bench
export LLAMA_BENCH=<llama.cpp build dir>/bin/llama-bench BENCH_LOCK_DIR=/tmp/bigmem.lock
scripts/bench_matrix.py rx    qwen3-8b --out results            # rustmlx: pp 512/4096, tg 64/8k/32k, 3 reps
scripts/bench_matrix.py llama qwen3-8b --out results            # llama-bench with the same lengths
scripts/bench_matrix.py rx    qwen4 --attn exact --out results  # Qwen4 cannot use flash attention
scripts/bench_matrix.py spec  muse15 --out results              # n-gram lookup off/on through `rustmlx serve`
scripts/bench_matrix.py table --out results [--after results_after]   # the markdown below
# a later build: RUSTMLX_BIN=<other worktree>/target/release/examples/bench_matrix scripts/bench_matrix.py rx ... --out results_after
```

Model keys (`qwen3-8b`, `muse15`, `gemma4-26b`, `glm47-flash`, `inkling2-mini`, `qwen4`, `mistral-small4`) map to
files under `~/models`, see `MODELS` in the script; any `.gguf` path works. The script holds the lock only for
the duration of one engine's batch on a model above 10 GB and waits 60 s before every hold so that other
waiters get in. A run that pushes swap above 30 GB is killed.

Since `f4bbde17` the rustmlx decode cells time `--steps` steps after one untimed step: a prompt of exactly 2^k tokens
(8192, 32768) fills the KV cache and the first decode step reallocates and copies it (hundreds of ms at 32k), which the
earlier cells averaged into the step time. Rows above without a commit are the baseline `4c7528f` cells. `bench_matrix --profile`
prints per-kernel-class tables, and the `tg` lines carry `gpu_ms` and `build_ms`.

## Baseline matrix (rustmlx `4c7528f`) and after rows (`071e971`)

Cells are median tok/s (min-max). In the llama.cpp prefill cells `*` marks the `-ub 2048` result, which was faster than `-ub 512` and is the one used (so every ratio is the printed rustmlx cell over the printed llama.cpp cell). "ratio" is rustmlx / llama.cpp (1.00 = parity). "rustmlx after" rows are main
`071e971` (Q4_K interleaved layout, new T1 Q4_K decode kernels, fused residual+norm and attention-gate
fold), Q4_K models only; "after / before" is the speed-up of that build over the baseline. K/V f16 on both
sides, flash attention (Qwen4: exact).

| model | metric | pp512 | pp4096 | tg@64 | tg@8192 | tg@32768 | load s (see note) | footprint GB |
|---|---|---|---|---|---|---|---|---|
| gemma4-26b | rustmlx | 1359.7 (967.1-1371.2) | 1178.7 (1171.0-1188.7) | 82.2 (77.3-82.8) | 71.4 (64.8-72.4) | 44.9 (40.6-46.4) | 20.8 | 34.4 |
| gemma4-26b | llama.cpp | 1960.6 (1937.5-1977.0) | 1967.8* (1943.9-2054.7) | 120.5 (114.8-122.6) | 112.2 (107.3-113.5) | 93.7 (86.4-94.4) | 6.8 | 2.8 |
| gemma4-26b | **ratio** | 0.69 | 0.60 | 0.68 | 0.64 | 0.48 | | |
| gemma4-26b | rustmlx `f4bbde17` (growth step untimed) | 1471.0 (725.6-1473.0) | 1424.0 (1423.0-1459.8) | 98.3 (98.1-98.7) | 93.6 (92.3-94.6) | 80.4 (80.3-80.5) | 17.0 | 34.4 |
| gemma4-26b | rustmlx `e2b652b4` | 1470.7 (1414.3-1470.7) | 1435.9 (1429.2-1510.1) | 100.2 (100.1-100.4) | 92.5 (92.4-92.7) | 81.5 (81.5-81.6) | 3.1 | 34.4 |
| gemma4-26b | **ratio `f4bbde17`** | 0.75 | 0.72 | 0.82 | 0.83 | 0.86 | | |
| gemma4-26b | **ratio `e2b652b4`** | 0.75 | 0.73 | 0.83 | 0.82 | 0.87 | | |
| gemma4-26b | rustmlx `bl-wideattn` vs `c7ad06d6` (`bench-prefill`, not `bench_matrix`: 1503-1539 / 1583-1670 before, 1547-1552 / 1621-1700 after) | +3 % | +2 % | | | | | |
| gemma4-26b | first decode step ms, before / after the 4096-row growth step | - | - | - | 190-206 / 162-203 | 783-916 / 573-610 | | |
| gemma4-26b | peak live GB at the first decode step, before / after | - | - | - | 33.0 / 32.2 | 44.1 / 37.8 | | |
| glm47-flash | rustmlx | 1244.7 (1080.5-1275.4) | 971.6 (950.5-994.3) | 50.3 (49.4-50.4) | 37.2 (28.3-38.4) | 22.1 (18.6-22.8) | 9.5 | 26.5 |
| glm47-flash | rustmlx after | 1309.4 (1123.9-1310.5) | 886.9 (836.3-917.1) | 44.0 (38.9-51.1) | 38.8 (28.4-39.0) | 21.9 (20.9-22.6) | 10.0 | 26.6 |
| glm47-flash | llama.cpp | 1480.8 (1470.0-1492.9) | 1115.6* (1086.5-1122.3) | 84.0 (83.8-84.6) | 54.9 (53.6-54.9) | 25.6 (24.8-26.0) | 1.6 | 4.5 |
| glm47-flash | **ratio** | 0.84 | 0.87 | 0.60 | 0.68 | 0.86 | | |
| glm47-flash | **ratio after** | 0.88 | 0.80 | 0.52 | 0.71 | 0.86 | | |
| glm47-flash | rustmlx `dcc3d704` | - | - | 66.4 (65.4-67.3) | 52.3 (51.6-53.0) | 27.6 (27.6-27.6) | | |
| glm47-flash | **ratio `dcc3d704`** | | | 0.79 | 0.95 | 1.08 | | |
| glm47-flash | after / before | 1.05 | 0.91 | 0.88 | 1.04 | 0.99 | | |
| inkling2-mini | rustmlx | 436.4 (296.1-629.3) | 421.9 (173.3-538.4) | 19.8 (18.3-20.4) | 18.3 (18.2-18.3) | 13.1 (3.6-13.3) | 23.1 | 45.6 |
| inkling2-mini | llama.cpp | 676.9 (664.6-689.5) | 557.8* (367.3-563.0) | 16.1 (11.7-16.3) | 14.1 (13.7-14.5) | 8.3 (8.1-8.3) | 11.5 | 4.4 |
| inkling2-mini | **ratio** | 0.64 | 0.76 | 1.23 | 1.30 | 1.58 | | |
| mistral-small4 | llama.cpp | 866.3* (860.8-876.7) | 904.7* (899.6-916.8) | 66.2 (64.9-68.0) | 53.9 (53.2-54.0) | 32.9 (32.9-32.9) | 33.1 | 2.3 |
| muse15-q6k | llama.cpp | 295.4 (287.0-299.6) | 288.8 (282.5-290.8) | 26.7 (26.0-26.7) | 24.7 (20.7-25.6) | 25.2 (25.1-25.2) | 10.7 | 1.9 |
| muse15 | rustmlx | 211.5 (204.7-230.0) | 234.3 (225.9-234.9) | 23.1 (19.0-24.5) | 21.6 (18.4-24.1) | 21.4 (19.3-21.4) | 11.0 | 23.9 |
| muse15 | rustmlx after | 221.8 (219.2-233.2) | 248.8 (247.4-249.0) | 30.9 (30.9-31.0) | 28.0 (25.0-28.2) | 24.2 (23.3-24.3) | 6.9 | 23.9 |
| muse15 | llama.cpp | 305.3 (304.1-310.9) | 299.7 (298.8-300.0) | 35.6 (35.1-35.8) | 35.4 (34.2-35.6) | 30.0 (23.8-31.9) | 1.4 | 1.9 |
| muse15 | **ratio** | 0.69 | 0.78 | 0.65 | 0.61 | 0.71 | | |
| muse15 | **ratio after** | 0.73 | 0.83 | 0.87 | 0.79 | 0.81 | | |
| muse15 | after / before | 1.05 | 1.06 | 1.34 | 1.30 | 1.13 | | |
| qwen3-8b | rustmlx | 770.6 (728.7-792.6) | 716.1 (692.7-723.8) | 72.4 (72.1-72.8) | 53.7 (53.6-53.9) | 29.5 (29.5-29.6) | 1.1 | 19.5 |
| qwen3-8b | rustmlx after | 844.5 (836.5-853.6) | 738.6 (738.5-742.6) | 74.9 (74.7-75.3) | 55.4 (54.2-55.8) | 30.1 (29.5-30.3) | 2.6 | 19.5 |
| qwen3-8b | llama.cpp | 1114.6* (1098.5-1118.4) | 1023.6* (891.5-1024.3) | 96.2 (95.5-97.3) | 78.7 (78.6-78.9) | 46.9 (45.7-48.0) | 5.2 | 11.5 |
| qwen3-8b | **ratio** | 0.69 | 0.70 | 0.75 | 0.68 | 0.63 | | |
| qwen3-8b | **ratio after** | 0.76 | 0.72 | 0.78 | 0.70 | 0.64 | | |
| qwen3-8b | after / before | 1.10 | 1.03 | 1.03 | 1.03 | 1.02 | | |
| qwen4 | rustmlx | 703.1 (128.9-1149.6) | 909.0 (361.0-915.4) | 65.0 (64.7-67.4) | 52.2 (52.0-54.0) | 38.0 (19.4-40.9) | 21.3 | 39.1 |
| qwen4 | llama.cpp | 1627.8* (1621.1-1633.5) | 1727.3* (1726.9-1729.9) | 72.4 (72.2-72.5) | 70.7 (70.7-71.0) | 66.0 (65.9-66.1) | 4.1 | 2.7 |
| qwen4 | **ratio** | 0.43 | 0.53 | 0.90 | 0.74 | 0.58 | | |
| qwen4 | rustmlx `461069a9` | 1441.4 (1440.8-1442.0) | 1160.2 (1155.9-1182.1) | 72.0 (70.9-72.4) | 60.7 (57.5-60.9) | 51.6 (45.3-52.2) | | |
| qwen4 | **ratio `461069a9`** | 0.89 | 0.67 | 1.00 | 0.86 | 0.78 | | |

"load s" is not the same quantity on both rows: rustmlx = GGUF open plus model load inside the process; llama.cpp = wall time of a whole 1-token `llama-bench` process (start-up, Metal set-up, load, one token), an upper bound. The rows' machine commits are in each result JSON (`machine.rustmlx`, taken from the benchmarked binary's checkout).

Notes on single rows:

- **Qwen4** runs `--attn exact`: its lightning-indexer (QSA) attention has its own sparse mask and refuses
  flash. **The baseline prefill cells (0.43 / 0.53) are polluted by shader compilation on the first repetition**
  (pp512 129 to 1150 tok/s, pp4096 361 to 915): warm, the baseline build measured about 1100-1175 tok/s at both
  lengths (about 0.7 against the llama.cpp cells). `bench_matrix` now runs one untimed prefill per length first
  (`kind=ppwarm`). The `461069a9` row is the optimised build (`d4b6567c` split-K for narrow GEMMs, `e946528b` GDN scan,
  `461069a9` flush pipelining; [PERFORMANCE_NOTES.md](PERFORMANCE_NOTES.md#qwen4-prefill-qwen35-35b-a3b-style-hybrid-december-2026)),
  measured the same day with the warm-up run excluded, 3 runs, the machine otherwise quiet; a rerun of the 4096
  cell later under load (a screen-sharing session) gave 824-1078, so treat it as +-10 %. llama.cpp re-run
  on the same day: 1584 (`-ub 512`) / 1605 (`-ub 2048`) at 512 and 1497 / 1698 at 4096; the ratios use the
  table's cells. Decode is unchanged (A/B interleaved: 71.1-71.7 against 71.1 tok/s at 64 tokens); its higher
  absolute numbers are the machine state of the day, not this change. Quality, 12-chunk `eval-ppl` on the README text
  corpus against the pre-change build: PPL 6.2105 against 6.1867, mean KLD 0.0093, same top p 96.6 % (the Fast
  tier reorders K sums: two runs of the same build give KLD 0). Against the Exact tier the new build is no further
  from the truth than the old one: KLD 0.00985 against 0.01046, same top p 96.8 % against 96.0 %, PPL 6.2105 and 6.1902
  around Exact's 6.1996 ([PERFORMANCE_NOTES.md](PERFORMANCE_NOTES.md#qwen4-prefill-qwen35-35b-a3b-style-hybrid-december-2026)).
- **Inkling-2-Mini** decodes faster than llama.cpp on this file (1.2-1.6x); llama.cpp's decode there is slow
  and noisy (11.7-16.3 tok/s at 64 tokens).
- **GLM-4.7-Flash after:** the 64-token cell of the after run shows 38.9-51.1 (machine noise); the clean
  interleaved A/B below is the number to use.
- **Mistral Small 4** needs 73 GB: see the section further down for its status.

### Muse Glimmer 1.5 Q6_K (extra rows)

`Muse-Glimmer-1.5-30B-Q6_K.gguf` (23.4 GB, bartowski), rustmlx on main `071e971` (the Q4_K work does not touch Q6_K),
llama.cpp `8f3abef`, same flags and 3 runs (the main table lists its llama.cpp row alone; `-ub 512` was the faster
prefill batch here):

| engine | pp512 | pp4096 | tg@64 | tg@8192 | tg@32768 |
|---|---|---|---|---|---|
| rustmlx | 213.0 | 223.4 | 22.2 | 21.3 | 19.2 |
| llama.cpp | 295.4 | 288.8 | 26.7 | 24.7 | 25.2 |
| ratio | 0.72 | 0.77 | 0.83 | 0.86 | 0.76 |

Q6_K decode is closer to llama.cpp (0.83) than the Q4_K baseline was (0.65), and the Q4_K "after" build
(0.87) has caught up with it; at 32k both engines' Muse decode flattens but llama.cpp stays higher.

### GLM-4.7-Flash clean A/B (bench-decode, 60 steps, 3 interleaved pairs, flash, f16 K/V)

| context | baseline `4c7528f` | after `071e971` |
|---|---|---|
| 64 | 50.5 / 50.6 / 50.6 tok/s | 51.1 / 51.4 / 50.9 tok/s |
| 8192 | 40.4 / 40.5 / 40.1 tok/s | 40.9 / 40.6 / 40.1 tok/s |

The Q4_K layout and the fusions move GLM-4.7-Flash by about 1% (the profile below shows why: its decode time
is in dense/Q8_0/F16 matmuls and MLA attention, not in Q4_K matvecs).

## Qwen4 with and without MTP speculation

`rustmlx generate --attn exact --kv-dtype f16 --mtp K` on a 44-token chat prompt, 256 greedy tokens, 3 runs per
K (median; the K=0 runs ranged 46.6-61.5 tok/s, the machine was shared). The llama.cpp build used here has
no MTP decoding, so its row stays at 72.4 tok/s at 64 tokens of context (`llama-bench`).

| MTP depth K | decode tok/s (median of 3) | draft tokens accepted |
|---|---|---|
| 0 (off) | 54.4 | - |
| 1 | 56.7 | 109 of 146 (75%) |
| 2 | 56.3 | 138 of 234 (59%) |
| 3 (the `serve` default) | 71.2 | 152 of 309 (49%) |

With K=3 rustmlx decodes Qwen4 at about 1.3x its own plain decode on this prompt, near llama.cpp's non-MTP
72.4 tok/s (the `bench_matrix` figure for plain rustmlx decode at 64 tokens is 65.0).

## N-gram speculation (`rustmlx serve --spec-ngram` / `--no-spec-ngram`)

Greedy 256 tokens through `/v1/completions` (one slot, flash, f16 K/V, `--no-mtp`), tokens per second from the
server's `--metrics` counters, 3 requests per cell after one warm-up request. "repetitive" is one sentence
repeated 24 times; "normal" is an open question. Report only; no llama.cpp comparison.

| model | prompt | n-gram off tok/s | n-gram on tok/s | on / off | drafted accepted (per request) |
|---|---|---|---|---|---|
| muse15 | repetitive | 26.2 (26.1-26.2) | 57.8 (56.7-58.5) | 2.21 | 191 of 191 |
| muse15 | normal | 26.0 (25.7-26.1) | 23.9 (23.5-24.0) | 0.92 | 1 of 42 |
| qwen3-8b | repetitive | 66.5 (65.5-69.3) | 177.5 (173.3-177.7) | 2.67 | 191 of 191 |
| qwen3-8b | normal | 69.1 (67.8-70.5) | 73.7 (73.4-73.8) | 1.07 | 16 of 63 |

On repeated text n-gram lookup is a large win (2.2x Muse 1.5, 2.7x Qwen3-8B, every drafted token accepted);
on a normal prompt it is neutral to slightly negative (0.92x on Muse 1.5, where 1 of 42 drafts was accepted
and each failed draft costs a wasted verify step, +7% on Qwen3-8B where 16 of 63 were accepted).

## Where we lag (baseline ratios, ranked)

**Stall-inflated cells.** The `tg@8192` and `tg@32768` cells of every row without a `f4bbde17` / `e2b652b4` commit were taken
before the KV growth fix and time the first decode step, which for a 2^k prompt reallocates and copies the whole cache (see
PERFORMANCE_NOTES.md; 0.25 s at 8k and 0.8 s at 32k on Gemma 4, proportionally less on smaller caches, e.g. Qwen3-8B). Their
ratios understate the engine and are not comparable with the corrected Gemma cells, so the ranking below is indicative only
for those cells (ranks 4 and 8 in particular).

Median ratio over all cells is 0.69 (prefill) and 0.68 (decode). Worst first:

| rank | cell | rustmlx | llama.cpp | ratio | where the time goes |
|---|---|---|---|---|---|
| 1 | Qwen4 prefill 512 | 703 (1441 after `461069a9`) | 1628 | 0.43 (0.89) | the baseline cell was first-run shader compilation; warm 0.70, profiled and fixed in part, see the note under the table |
| 2 | Gemma 4 26B-A4B decode at 32k | 44.9 (80.4 re-measured) | 93.7 | 0.48 (0.86) | mostly a measurement artifact: a 32768-token prompt fills the KV cache exactly, the first decode step reallocates and copies it, and the cell averaged that stall into 256 steps; with the first step untimed the cell reads 80.4 tok/s, see [PERFORMANCE_NOTES.md](PERFORMANCE_NOTES.md) |
| 3 | Qwen4 prefill 4096 | 909 (1160 after) | 1727 | 0.53 (0.67) | as above; MoE and dense GGUF GEMMs at 8 to 15 TFLOP/s, QSA attention 10 % |
| 4 | Qwen4 decode at 32k | 38.0 | 66.0 | 0.58 | not profiled (hypothesis: exact attention at long context, 65 to 38) |
| 5 | Gemma 4 prefill 4096 | 1179 (1424 re-measured) | 1968 | 0.60 (0.72) | dense Q4_0 matmuls 37%, MoE bucket matmuls 35%, D=512 / SWA flash prefill 15% (profile in PERFORMANCE_NOTES.md); the 1179 was taken under load |
| 6 | GLM-4.7-Flash decode 64 | 50.3 (66.4 at `dcc3d704`) | 84.0 | 0.60 (0.79) | 34% of the step was `t1_dense_mm` (fixed, see the MLA profile) |
| 7 | Muse 1.5 decode at 8k | 21.6 | 35.4 | 0.61 | Q4_K matvec layout (largely fixed in `071e971`: 0.79) |
| 8 | Qwen3-8B decode at 32k | 29.5 | 46.9 | 0.63 | flash decode attention at depth |
| 9-12 | Gemma 4 decode 8k / 64, Inkling prefill 512, Muse 1.5 decode 64 | | | 0.64-0.68 | |

Reading across models: **short-context decode** is 0.60-0.75 on every Q4_K/Q4_0 MoE and dense model (weight
streaming and dispatch overhead; `071e971` lifts Muse 1.5 to 0.87), **decode at depth** loses a further
0.05-0.15 (our flash decode attention reads K/V at a fraction of memory bandwidth, see the MLA microbenchmark:
80 GB/s of 800), and **prefill** is 0.60-0.85 everywhere (llama.cpp's prefill matmuls are about 1.3-1.5x
faster; Qwen4's looked 2x faster but that was first-run shader compilation, about 1.4x warm before and 1.1x after the Qwen4 work). The only cells where we lead are Inkling-2-Mini decode (1.2-1.6x).

## MLA decode profile (GLM-4.7-Flash and Mistral Small 4)

Both models use native MLA over a single-head latent cache. Shapes (GGUF metadata):

| | GLM-4.7-Flash | Mistral Small 4 |
|---|---|---|
| layers / heads | 47 / 20 | 36 / 32 |
| latent width `dk` (kv_lora + rope) / value width `dv` | 576 (512 + 64) / 512 | 320 (256 + 64) / 256 |
| latent K/V bytes per token (f16/bf16) | 54,144 | 23,040 |
| latent K/V bytes at 8k / 32k / 128k tokens | 0.44 / 1.77 / 7.1 GB | 0.19 / 0.75 / 3.0 GB |
| weight bytes read per token (approx: file x active fraction, 4 of 64 / 4 of 128 experts) | about 2 GB | about 4 GB |
| latent share of decode bytes at 8k / 32k / 128k | 18% / 47% / 78% | 4% / 16% / 43% |

(The weight figures are estimates from the active-parameter fraction; the byte shares are therefore
approximate.) Decode time at depth is consistent with that: GLM-4.7-Flash goes from 20.0 ms/token at 64 tokens
to 25.1 ms at 8k and 42.3 ms at 32k, an extra 22 ms for 1.77 GB, i.e. about 80 GB/s.

**GLM-4.7-Flash, `bench-decode --profile`, flash, f16 K/V, baseline `4c7528f`** (the profile runs one command buffer per node, which inflates the sum: the classes below add up to 21.8 ms at 64 tokens against 18.4 ms GPU time per step in normal mode, and the percentages are of the profile sum, so every saving quoted below is an upper bound, about 15% smaller in real time; GPU time per token; 1457
dispatches per token, 31 per layer; host graph build 0.3-0.4 ms; wall 20.0 ms against 18.4 ms GPU at 64 tokens
so about 8% of the step is host/idle gap):

| kernel class | 64 tokens | 8k | 32k |
|---|---|---|---|
| `t1_mla_attn` (split-K MLA decode attention + reduce) | 1.74 ms (8%) | 6.7 ms (25%) | 23.5 ms (55%) |
| `t1_dense_mm` (145 nodes: q_b F16, k_b / v_b Q8_0 absorbed matmuls) | 7.5 ms (34%) | 7.4 ms (28%) | 7.3 ms (17%) |
| `t1_gguf_mm` (231 nodes: q_a, kv_a, o_proj, shared experts) | 3.5 ms (16%) | 3.5 ms (13%) | 3.5 ms (8%) |
| `t1_moe_gguf_qmv_act` + `t1_moe_gguf_mm` (routed experts) | 2.9 ms (13%) | 2.9 ms (11%) | 3.0 ms (7%) |
| norms (`RmsNorm`, `fused+RmsNorm`, includes the kv_a layernorm) | 1.5 ms (7%) | 1.5 ms (6%) | 1.4 ms (3%) |
| `Concat` (94 nodes: q/k rope+nope joins) | 0.9 ms (4%) | 0.9 ms | 0.9 ms |
| fused elementwise + residual | 1.1 ms (5%) | 1.1 ms | 1.0 ms |
| `WriteSlice` (latent K/V write) | 0.27 ms (1.3%) | 0.26 ms | 0.25 ms |
| `t1_gguf_qmv_act` (47) / TopK / Rope / GatherLast / Sum / other | about 2.5 ms (12%) | about 2.5 ms | about 2.3 ms |

Ranked by what could be saved at 8k-32k context:

1. **MLA attention kernel (T1 split-K), 6.7 ms at 8k, 23.5 ms at 32k.** One-layer microbenchmark
   (`examples/bench_mla`, synthetic data, f32 q, f16 latent, GPU time per call, idle GPU, clock warmed):

   | keys | GLM Exact (T2) | GLM Fast (T1 split-K) | Mistral Exact | Mistral Fast |
   |---|---|---|---|---|
   | 64 | 76 us | 26 us | 59 us | 24 us |
   | 2048 | 760 us (3.1 GB/s) | 50 us (47 GB/s) | 771 us (1.7 GB/s) | 55 us (24 GB/s) |
   | 8192 | 2946 us (3.2 GB/s) | 134 us (70 GB/s) | 2957 us (1.8 GB/s) | 169 us (31 GB/s) |
   | 32768 | 11873 us (3.2 GB/s) | 473 us (80 GB/s) | 11850 us (1.8 GB/s) | 621 us (34 GB/s) |

   After `bl-mladecode` commit 1 (more splits, 8-simdgroup merge), same benchmark, median GPU us per call with
   the latent rotating through >= 256 MB of copies so every call streams from DRAM like a decode step (the hot,
   single-latent numbers above flatter the kernel: 377 us at 32k on GLM; in the model one call is about 470 us):

   | keys | GLM before | GLM after | Mistral before | Mistral after |
   |---|---|---|---|---|
   | 2048 | 87 | 82 | 79 | 78 |
   | 8192 | 140-279 | 119-241 (bimodal) | 242-250 | 210-221 |
   | 32768 | 500 | 472 | 738 | 583 |

   In the model the GLM profile's `t1_mla_attn` at 32k goes from 23.5 to 22.2 ms per token (47 calls, about 6%):
   the split change is a small win, not the 4-8x the bandwidth headroom suggested (see the remaining gap below).

   GB/s is the latent read once (`keys x dk x 2` bytes) per call. The Fast kernel reaches 80 GB/s on GLM and
   34 GB/s on Mistral against about 700 GB/s achievable: at 32k a call would take 50-60 us instead of 473 us,
   saving up to **20 ms of GLM's 42 ms** step and about 20 ms of Mistral's. The split count used to be capped
   (`rows*splits <= 256` workgroups, at most 32), so a 20-head decode launched only about 13 split-groups;
   it now aims for 1024 workgroups (at least 64 keys per split, at most 128 splits) and the merge kernel
   runs 8 simdgroups per row (see the "after" table below). The remaining gap is the cache traffic of every head re-reading the
   shared latent (a loads-only version of the kernel takes about 230 us at 32k on GLM) plus about 100
   instructions per key per head; head-grouped variants (4 heads per threadgroup, tgmem-staged tiles) were
   measured and were not faster. A matrix-unit (`simdgroup_matrix`) decode kernel was the open lever; see "The `simdgroup_matrix` decode kernel" below.
2. **`t1_dense_mm`, 7.4 ms per token at any context (17-34%).** 145 nodes (about 3 per layer) take 51 us each
   (profile mode, one command buffer per node, so each includes about 9 us of fixed cost). The two absorbed per-head
   matmuls (`q_nope @ W_uk` [20, 1, 192] x [20, 192, 512] and `o_lat @ W_uv` [20, 1, 512] x [20, 512, 256]) hold
   **f32** weights after the loader's dequantisation (7.9 and 10.5 MB per layer) and ran the exact-contract
   `matvec1n` kernel, whose sequential K chain over 8-column tiles costs 74 us and 32 us per node chained on the
   idle machine (`examples/bench_dense_mv`, 24 distinct weights), about 100-330 GB/s. The q_b Linear already runs at
   about 760 GB/s (21 us f32) on that kernel and is unchanged. Fast mode now runs `t1_dense_mv_nc`
   (`dense_mv_t1.metal`) for `M == 1`, f16 / bf16 / f32, N-contiguous weights: 8 simdgroups split K, lanes own 4
   columns, f32 accumulation, one rounding (results differ from the exact chain in the last bits only):
   **W_uk 74 -> 10.7 us and W_uv 32 -> 12.8 us per node (740-820 GB/s)**. GLM-4.7-Flash decode at 64 tokens:
   **19.69 -> 16.02 ms/token (50.8 -> 62.4 tok/s, `bench-decode` 60 steps, gpu 18.3 -> 14.7 ms)**.
   The 46 MoE routers (f32 [64, 2048], K-contiguous, 0.5 MB each) were the other `t1_dense_mm` nodes: a
   K-contiguous variant `t1_dense_mv_kc` (one simdgroup per output, `simd_sum`) for outputs up to 640 columns
   takes the profile's `t1_dense_mm` from 3.87 to 2.90 ms (145 nodes, 9 us of that per node is the profile's own
   command buffer) and decode from 15.89 to 15.24 ms/token (62.9 -> 65.6 tok/s).
3. **Dispatch and small ops, about 6 ms at any context.** `Concat` (0.9 ms), norms (1.5 ms; the kv_a
   layernorm, the q_a layernorm and the pre-attention norm are separate dispatches), elementwise and
   residuals (1.1 ms), `WriteSlice` (0.27 ms), TopK/Rope/GatherLast/Sum (about 1.5 ms). The listed fusions
   (kv_a write plus layernorm into the kv_a matvec epilogue; residual plus the next norm into the o_proj
   epilogue) touch at most `WriteSlice` + part of the norms + residual, about 1.5-2 ms of the 19-20 ms
   (8-10%), with 1457 dispatches per token as the other cost (GPU 18.4 ms of 20.0 ms wall).
4. **Quantised matvecs (`t1_gguf_mm`, MoE kernels, 6.5 ms)** are close to their byte count: the Q4_K layout
   work moves them little for GLM (clean A/B above: +1%).
5. **Quantised latent cache:** `--kv-quant q8|q4` is **refused** for MLA models
   (`mla_append: sliding-window and quantized MLA latent caches are not yet supported`); only the store
   dtype (`--kv-dtype f16|bf16|f32`) applies. A q8 latent would halve the 1.77 GB at 32k (saving at most
   half of the attention bytes), but the kernel is not bandwidth-limited yet, so fix item 1 first.

**Results of the MLA decode work (`bl-mladecode`, build `dcc3d704`).** GLM-4.7-Flash-UD-Q4_K_XL, `bench-decode
--attn flash --kv-dtype=f16`, 60 steps, baseline `188a69ea` against the new build, 2 interleaved pairs each, idle machine:

| context | baseline ms/token (tok/s) | new ms/token (tok/s) | speed-up | llama.cpp tok/s | ratio before -> after |
|---|---|---|---|---|---|
| 64 | 19.4 (51.5) | 15.1 (66.4) | 1.29x | 84.0 | 0.61 -> 0.79 |
| 8192 | 24.5 (40.8) | 19.1 (52.3) | 1.28x | 54.9 | 0.74 -> 0.95 |
| 32768 | 41.8 (23.9) | 36.3 (27.6) | 1.15x | 25.6 | 0.93 -> 1.08 |

(The ratios use this A/B's `bench-decode` numbers over the matrix's `llama-bench` cells; the matrix rustmlx cells of
the baseline measured 50.3 / 37.2 / 22.1.) The three commits: the one-row decode matvec for the f32 absorbed `W_uk` /
`W_uv` (74 and 32 us per node, now 11 and 13) was most of it, the K-contiguous variant for the 46 MoE routers took
`t1_dense_mm` from 3.87 to 2.90 ms (profile) and 0.6 ms of the step, and the split-K retune moves the attention
about 6% (GLM) to 21% (Mistral, synthetic shape) at 32k. Quality: 100 teacher-forced decode steps after an 8000
token prefill (`decode_logits`, top-1 and full-vocabulary KL of the new build against the baseline build):
**top-1 agreement 100/100, mean KL 6.4e-12, max KL 3.1e-11**. GPU time at 64 tokens fell from 18.3 to about 14 ms
per step. Dispatches per token are unchanged (1456): the fusions in item 3 were not attempted.

**The `simdgroup_matrix` decode kernel (`bl-mlasgm`, `mla_decode_mm_t1.metal`).** The kernel the paragraph above asked
for. One threadgroup owns 8 heads (the M dimension of every 8x8 tile), one batch element and one split of the keys, so
a latent row is read by `ceil(H / 8)` threadgroups (3 on GLM, 4 on Mistral) instead of once per head, and once inside a
threadgroup: simdgroup `s` owns a 64-column slice of the row (`dk / 64` simdgroups: 9 on GLM, 5 on Mistral), loads it
with 16-byte lane loads, restages it (as half for an f16 latent, bfloat for a bf16 latent) through a private threadgroup tile, and the same data serves as K for the
scores (a partial `[8 keys x 8 heads]` tile per slice, summed across simdgroups in threadgroup memory) and as V for
`P V` (simdgroup `s < dv / 64` owns columns `64 s .. 64 s + 63`, 8 `float` accumulator tiles). The softmax runs per head
on 32-key blocks with a diagonal-matrix rescale of the accumulators only when a running maximum moved; the partials have
the scalar kernel's layout, so `t1_attn_mla_reduce` is unchanged. Scope: `tq == 1`, f16 latent, or bf16 latent on Apple9+ (f16 / bf16 / f32
queries), `dk` and `dv` multiples of 64 with `dk <= 576` (GLM-4.7-Flash, Mistral Small 4, DeepSeek-V2/V3/R1 and Kimi
shapes), chosen at encode time from the shape and `GpuCaps::simdgroup_f16_f32` (Apple7+); everything else, including
`tq` 2-16 and an f32 latent, keeps the scalar split-K kernel. Q is float, the staged latent keeps its type (never narrowed to half), scores and the output
accumulate in float. The split scratch is capped at 32 MiB like the scalar path (batches and head groups are dispatched in chunks), and
the pipeline's thread count and threadgroup memory (31.4 KB at `dk = 576`) are checked before encoding, falling back to the scalar kernel.
`RUSTMLX_MLA_SCALAR=1` forces the scalar kernel for A/B runs (a debugging switch, read once).

GLM-4.7-Flash-UD-Q4_K_XL, `bench-decode --attn flash --kv-dtype=f16`, 60 steps, 3 interleaved pairs on the same build
(`RUSTMLX_MLA_SCALAR=1` against the default), on a machine with a load average of 15-19 (other agents ran between the
runs, so medians at 8k are unusable and the best step is quoted there; 32k and 64 medians are clean):

| context | scalar kernel ms/token (tok/s) | matrix kernel ms/token (tok/s) | gain |
|---|---|---|---|
| 64 | 15.54 / 15.37 / 15.70 (64.4 / 65.1 / 63.7) | 15.70 / 15.34 / 15.36 (63.7 / 65.2 / 65.1) | none (scalar kernel below 4096 keys) |
| 8192, best step | 19.03 / 46.1 (load) / 19.19 | 51.7 (load) / 17.60 / 18.00 | +6 - 8% |
| 32768 | 56.6 (load) / 37.82 / 36.54 (17.7 / 26.4 / 27.4) | 27.59 / 28.31 / 27.83 (36.2 / 35.3 / 35.9) | +30% (median of the two clean pairs) |

That is about 190 us per layer saved at 32k (the in-model scalar call was about 470 us at 32k): the attention
takes 22 ms of the 36.7 ms token before and about 13 ms after. The projection was 42 tok/s at 32k and 62 at 8k; the
kernel reaches about 36 and 57-60. Per call, the DRAM-streaming `bench_mla` (minimum of 80-100 calls, because the
medians swing 2x with the other agents' load):

| keys | scalar split-K (min us) | matrix kernel (min us) | per call |
|---|---|---|---|
| 1024 | 46 - 78 | 79 | scalar (not used) |
| 2048 | 80 - 139 | 95 | scalar (not used) |
| 4096 | 86 - 121 | 63 - 69 | 1.4 - 1.8x |
| 8192 | 114 | 75 - 95 | 1.2 - 1.5x |
| 32768 | 392 | 250 - 321 | 1.2 - 1.6x |

The gain per call is below the 3x aimed at: the quietest pair of runs gives 392 -> 250 us at 32k (1.6x), and in the
model the 32k token went from 36.5 - 37.8 to 27.6 - 28.3 ms. The matrix kernel needs at least 4096 visible keys
(`MLA_MM_MIN_KEYS`; `RUSTMLX_MLA_MM_MIN_KEYS` is a test hook, floored at 1): below that it has too few threadgroups
(3 head groups times keys / 256 splits) to hide latency and the scalar kernel is as fast or faster, so shorter contexts keep the scalar kernel.
Decode numerics (`decode_logits`, 229 teacher-forced steps after a 6000-token prefill, f16 K/V, matrix kernel against
the scalar kernel): top-1 228/229, mean KL 6.6e-4, max 9.1e-2 at one near-tied step; the same kernel with a different split
count (reordering only) gives mean KL 3.0e-4, top-1 228/229, so the difference is of the order of what any reordering of the sums does to this model.

What the kernel is bound by, from ablations (loads only, no scores, no `P V`, no softmax, single threadgroup): the
matrix unit itself needs about 125 us at 32k on GLM (1.67 M 8x8x8 products at roughly 6 cycles each, 24 padded head rows
for 20 heads), the 16-byte loads alone about 70 us (3 reads of the latent, mostly from the system cache), and the
staging round trip (threadgroup store, 8 tile loads, two simdgroup barriers) plus the softmax the remaining 60-100 us.
The per-call gain is 1.2 - 1.6x on GLM at 32k (an earlier quiet-machine measurement gave about 1.7x on GLM and 2x on the Mistral shape), not the 3x a perfect overlap of the three would give.
Measured and not faster (not kept): 16 heads per threadgroup (two head tiles: 337 us, the padding for 20 heads costs
more than the saved reloads), 16-key blocks (268 us), a register prefetch of the next block's rows (295 us), keeping
the staged tiles in registers for `P V` (840 us: 32 resident matrix registers spill), filling operand tiles with
`thread_elements()` straight from the 16-byte loads (1.2 ms even for a loads-only pass: each element write is slow),
a touch-prefetch of the next block (no change), a transposed score layout with an unrolled cross-simdgroup sum (no
change), and shrinking the threadgroup memory to see whether occupancy limits it (no change). What remains: a
producer / consumer split between loader and matrix simdgroups so the staging overlaps the products, and fewer
registers per thread (about 100 plus 30 KB of threadgroup memory per 288-thread group). GLM's 20 heads pad to 24 (17%
of the products are wasted). Mistral Small 4 was not run in the model (73 GB; memory was not free enough for the
15 GB margin); its attention is measured on the synthetic shape only.

**Exact (T2) tier.** `try_mla_attention` runs three kernels: `mla_scores` (one thread per key, a sequential
576-long FMA chain, grid over keys), `mla_softmax` (one 256-lane workgroup per head, fixed tree) and `mla_pv`
(one thread per output column, a **sequential chain over all keys**, 2 workgroups per head). The key axis is
parallel only in the scores stage; the P @ V reduction is one serial chain of `tk` FMAs, defined that way by
the CPU reference (`crates/reference/src/mla.rs`: `dot_chain(n_vis, ...)`, strictly sequential). It is not
split-K and has no tree. Measured: GLM-4.7-Flash `--exact --attn exact` decodes at **160.7 ms/token at 8k**
(6.2 tok/s, 1508 dispatches) against 25.1 ms in Fast, and the same call costs 11.9 ms per layer at 32k
(about 575 ms/token, 1.7 tok/s; the 32k Exact prefill alone would take over 30 minutes, so it was not run). The
8k Exact prefill took 126 s against 10 s in Fast. An Exact-tier split-K that is bit-identical to the CPU
reference cannot be a kernel change alone: the reference would have to define the same split structure and
a fixed reduction tree (for example 8 contiguous key ranges, each a sequential chain, merged by a fixed
pairwise tree, with the softmax-normalised probabilities rounded the same way). That changes the T2
contract for the MLA op, the reference (`crates/reference/src/mla.rs`), every GLM / DeepSeek2 /
Mistral 4 exactness golden hash, and the MLA text of [FP_CONTRACT.md](FP_CONTRACT.md). Expected gain with
8 splits: the `mla_pv` chain shrinks 8x, so about 2.9 to about 0.5 ms per layer at 8k (about 115 ms of the
160 ms token) and 11.9 to about 1.7 ms at 32k (about 480 ms of 575 ms). Because the Exact tier exists for
verification (it is 6-25x slower than Fast for MLA anyway and is not used for serving), this **can wait**:
the Fast kernel (item 1) is worth 20 ms per token at 32k in the tier users run; the Exact split-K would
only make the verification mode less painful at long context.

**Mistral Small 4.** llama.cpp decodes it at 66 / 54 / 33 tok/s (64 / 8k / 32k) and prefills 866 / 905 tok/s (`-ub 2048`)
(table above). The rustmlx baseline row is **not measured**: the first load of the 73 GB file at `4c7528f`
(3 GB over-commit margin, other jobs resident) thrashed (swap rose from 4 GB to 79 GB, RSS stayed at 125 MB for
10 min) and was killed; the driver now refuses to start such a hold unless swap is under 10 GB and kills
a run that pushes swap past 30 GB. Re-run `scripts/bench_matrix.py rx mistral-small4` alone, after the
zero-copy mapping work, on an otherwise idle machine. Its MLA microbenchmark above (36 layers, 32 heads,
`dk` 320) predicts the Fast attention at 32k costs 36 x 0.62 ms = 22 ms per token (latent 0.75 GB, 34 GB/s),
against about 1.1 ms for the 0.75 GB latent read at 700 GB/s, so the same kernel item applies; its Exact tier is as slow per
layer as GLM's (11.9 ms at 32k) because the sequential P @ V chain, not the latent width, sets the time.
