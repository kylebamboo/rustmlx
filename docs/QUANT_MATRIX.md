# Quant matrix: rustmlx vs llama.cpp per GGUF quantisation type

One file per type, both engines on the same file (M3 Ultra, 96 GB, 2026-12-19/20): decode and prefill speed, and
correctness (perplexity and KL divergence against llama.cpp's own logits). Method and flags of the speed side:
[PERFORMANCE_MATRIX.md](PERFORMANCE_MATRIX.md); of the quality side: [EVAL.md](EVAL.md). Qwen3-8B (Q4_K_M, Q5_0, Q5_K_M, Q6_K,
Q8_0), Muse Glimmer 1.5 30B (Q4_0, Q6_K, Q8_0), gpt-oss-20b (MXFP4); builds: llama.cpp master of 2026-12-19, rustmlx main
`c3df8532` plus the commits of this branch (the "after" rows).

## Commands

```sh
scripts/bench_matrix.py rx    FILE.gguf --prefill 512 --decode 64,8192 --out DIR   # 3 reps per call
scripts/bench_matrix.py llama FILE.gguf --prefill 512 --decode 64,8192 --out DIR   # llama-bench, same lengths
llama-perplexity -m FILE.gguf -f corpus.txt -c 512 --chunks 12 -ngl 99 --kl-divergence-base BASE      # corpus: the README text
eval_ppl -m FILE.gguf -f corpus.txt -c 512 --chunks 12 --kl-divergence-base BASE --kl-divergence [--exact]
bench_decode FILE.gguf 40 CTX --attn flash --kv-dtype=f16 [--profile|--timeline]     # per-kernel decode profile
bench_muse_decode 150 muse q4_0            # synthetic per-shape matvec GB/s; `150 moe mxfp4 gptoss` for the gathered kernel
decode_logits dump FILE.gguf TEXT OUT.bin 300 16; decode_logits cmp A.bin B.bin V    # 300-step KL / top-1 between builds
```

## Speed (tok/s, median and (min-max) over 4 to 6 runs; two to four interleaved rounds of both engines)

The machine was shared with other agents' builds and test runs, so single runs vary by 2x; the ratio column gives
median / best-of-runs. Clean A/B pairs on a quiet GPU (the GPU utilisation gate of the driver) are quoted in the text.
Prefill is `pp512` (tokens/s), decode `tg` at 64 and 8192 tokens of context, f16 K/V, flash attention. llama.cpp's
footprint is not comparable (it maps the weights).

| model | engine | pp512 | tg@64 | tg@8192 | footprint GB |
|---|---|---|---|---|---|
| Qwen3-8B Q4_K_M | rustmlx | 859.3 (809.5-869.5) | 78.4 (64.6-80.1) | 57.9 (44.7-58.6) | 9.4 |
| | llama.cpp | 1080.5 (661.7-1124.8) | 76.1 (67.4-97.8) | 59.9 (13.3-79.7) | 2.9 |
| | **ratio** (median / best) | 0.80 / 0.77 | 1.03 / 0.82 | 0.97 / 0.74 | |
| Qwen3-8B Q5_0 | rustmlx | 811.9 (750.9-869.6) | 66.0 (35.4-71.2) | 46.5 (23.7-53.0) | 11.7 |
| | llama.cpp | 1070.2 (664.5-1089.3) | 77.1 (43.1-78.7) | 65.0 (39.1-66.3) | 2.9 |
| | **ratio** (median / best) | 0.76 / 0.80 | 0.86 / 0.90 | 0.72 / 0.80 | |
| Qwen3-8B Q5_K_M | rustmlx | 824.9 (634.4-847.3) | 73.2 (43.3-78.0) | 55.0 (35.3-58.4) | 11.4 |
| | llama.cpp | 1035.9 (1000.6-1041.7) | 70.2 (31.9-74.5) | 61.4 (47.4-65.2) | 2.9 |
| | **ratio** (median / best) | 0.80 / 0.81 | 1.04 / 1.05 | 0.90 / 0.90 | |
| Qwen3-8B Q6_K | rustmlx | 850.1 (814.5-856.7) | 75.9 (66.4-77.6) | 57.2 (49.3-57.8) | 12.2 |
| | llama.cpp | 1097.8 (1096.5-1099.0) | 82.1 (78.9-82.3) | 69.4 (67.6-70.3) | 2.9 |
| | **ratio** (median / best) | 0.77 / 0.78 | 0.92 / 0.94 | 0.82 / 0.82 | |
| Qwen3-8B Q8_0 | rustmlx | 865.0 (796.6-876.1) | 67.2 (30.9-68.1) | 51.6 (14.5-52.1) | 14.2 |
| | llama.cpp | 1170.5 (1110.6-1172.1) | 71.6 (27.2-73.7) | 62.3 (27.4-64.4) | 2.9 |
| | **ratio** (median / best) | 0.74 / 0.75 | 0.94 / 0.92 | 0.83 / 0.81 | |
| gpt-oss-20b MXFP4 (before the decode attention kernel) | rustmlx | 1495.7 (1101.2-1689.2) | 86.5 (43.0-109.5) | 54.6 (40.5-63.0) | 16.2 |
| | llama.cpp | 2153.5 (2007.5-2185.6) | 144.5 (141.5-146.4) | 130.5 (98.6-136.2) | 1.0 |
| | **ratio** (median / best) | 0.69 / 0.77 | 0.60 / 0.75 | 0.42 / 0.46 | |
| gpt-oss-20b MXFP4 (after) | rustmlx | 1690.4 (1533.8-1706.4) | 117.4 (116.2-120.1) | 97.9 (97.5-98.3) | 16.1 |
| | llama.cpp | 2197.6 (1949.6-2207.9) | 141.1 (139.5-146.4) | 130.3 (98.6-136.2) | 1.0 |
| | **ratio** (median / best) | 0.77 / 0.77 | 0.83 / 0.82 | 0.75 / 0.72 | |
| Qwen3-8B NVFP4 (one run, bf16 K/V; `IwakuraRein/Qwen3-8B-NVFP4-GGUF`) | rustmlx | 920.4 | 75.6 | 55.9 | 12.9 |
| | llama.cpp | 1053.1 | 82.7 | 69.9 | 2.9 |
| | **ratio** | 0.87 | 0.91 | 0.80 | |
| Muse 1.5 Q4_0 (planar rows) | rustmlx | 241.1 (232.2-254.3) | 32.5 (31.9-32.6) | 29.7 (28.0-30.1) | 20.2 |
| | llama.cpp | 339.1 (333.8-339.4) | 36.6 (33.2-37.2) | 36.1 (26.7-36.8) | 1.0 |
| | **ratio** (median / best) | 0.71 / 0.75 | 0.89 / 0.88 | 0.82 / 0.82 | |
| Muse 1.5 Q4_0 (pair-interleaved rows) | rustmlx | 241.0 (231.2-260.2) | 35.9 (35.9-35.9) | 32.8 (32.8-32.9) | 20.3 |
| | llama.cpp | 339.0 (338.2-339.8) | 37.0 (33.2-37.2) | 35.8 (26.7-36.8) | 1.0 |
| | **ratio** (median / best) | 0.71 / 0.77 | 0.97 / 0.97 | 0.92 / 0.89 | |
| Muse 1.5 Q6_K | rustmlx | 211.9 (171.9-235.8) | 26.7 (25.6-27.1) | 25.3 (22.3-25.6) | 28.1 |
| | llama.cpp | 312.8 (302.8-317.4) | 26.9 (26.8-27.1) | 26.1 (19.5-26.4) | 1.0 |
| | **ratio** (median / best) | 0.68 / 0.74 | 0.99 / 1.00 | 0.97 / 0.97 | |
| Muse 1.5 Q8_0 | rustmlx | 198.6 (184.9-226.1) | 17.2 (6.8-22.1) | 12.5 (1.7-21.4) | 35.0 |
| | llama.cpp | 320.7 (289.3-326.5) | 23.0 (18.4-23.7) | 23.2 (21.6-23.4) | 1.0 |
| | **ratio** (median / best) | 0.62 / 0.69 | 0.75 / 0.93 | 0.54 / 0.91 | |

## Correctness (12 chunks x 512 tokens, 3 060 scored; KLD and top-1 against llama.cpp's logits of the same file)

| model | llama.cpp PPL | Fast PPL | Fast KLD | Fast top-1 % | Exact PPL | Exact KLD | Exact top-1 % |
|---|---|---|---|---|---|---|---|
| Qwen3-8B Q4_K_M | 12.4064 | 12.426091 | 0.000378 | 99.444 | 12.425210 | 0.000376 | 99.477 |
| Qwen3-8B Q5_0 | 12.3076 | 12.308420 | 0.000002 | 99.967 | 12.308537 | 0.000001 | 99.935 |
| Qwen3-8B Q5_K_M | 12.3375 | 12.337598 | 0.000002 | 99.902 | 12.337409 | 0.000009 | 99.902 |
| Qwen3-8B Q6_K | 12.1929 | 12.193707 | 0.000002 | 99.935 | 12.192990 | 0.000001 | 99.935 |
| Qwen3-8B Q8_0 | 12.1828 | 12.182776 | 0.000001 | 100.000 | 12.182710 | 0.000001 | 99.967 |
| gpt-oss-20b MXFP4 (before the decode attention kernel) | 11.1066 | 11.124350 | 0.000682 | 99.314 | - | - | - |
| gpt-oss-20b MXFP4 (after) | 11.1066 | 11.124350 | 0.000682 | 99.314 | - | - | - |
| Qwen3-8B NVFP4, bf16 activations | 12.3519 | 12.371432 | 0.000838 | 98.203 | 12.365845 | 0.000699 | 98.203 |
| Qwen3-8B NVFP4, `--f32-residual` | 12.3519 | 12.352072 | 0.000003 | 99.869 | 12.351841 | 0.000002 | 99.967 |
| Qwen3.5-0.8B Q1_0 (`WariHima/Qwen3.5-0.8B-Q1_0-GGUF`; PPL 1.1e7: a 1-bit 0.8B) | 11246702.5 | 11245361.0 | 0.000002 | 99.837 | 11244026.1 | 0.000001 | 99.902 |
| Ternary-Bonsai 1.7B Q2_0 g64 (`prism-ml`, rope `yarn` patched to `none` in a copy for both engines) | 22.6093 | 22.608619 | 0.000001 | 100.000 | 22.608828 | 0.000000 | 99.967 |
| AitherBits 4B v2 PTQ1_0 (Qwen3.5, `Aitherium`; PPL 2.8e4) | 28013.0 | 28014.43 | 0.000009 | 99.902 | 28017.31 | 0.000016 | 99.641 |
| Muse 1.5 Q4_0 (planar rows) | 6.2400 | 6.240038 | 0.000002 | 99.935 | - | - | - |
| Muse 1.5 Q4_0 (pair-interleaved rows) | 6.2400 | 6.240038 | 0.000002 | 99.935 | - | - | - |
| Muse 1.5 Q6_K | 6.0682 | 6.068146 | 0.000006 | 100.000 | - | - | - |
| Muse 1.5 Q8_0 | 6.0814 | 6.081391 | 0.000002 | 100.000 | - | - | - |


Every type matches llama.cpp: PPL within 0.2% (Q4_K_M, the one outlier, +0.16%), KLD below 1e-5 for Q5_0, Q5_K_M, Q6_K, Q8_0 and all
three Muse files. Two figures are larger and understood: **Q4_K_M** (KLD 3.8e-4, the same under `--exact`: the Q4_K tensors differ
between the engines by about 50x more than Q6_K / Q8_0, see EVAL.md) and **gpt-oss MXFP4** (6.8e-4; its own Fast-vs-Exact
distance over 300 decode steps is 6.7e-4 to 1.0e-3). No type has wrong numerics. Exact was run on the Qwen3 files only (it is slow
on the 30B ones).

**NVFP4, Q1_0, Q2_0, PTQ1_0** (added 2026-12-20; one 12 x 512-token run per file, `corpus.txt`; llama.cpp build 13368 with ggml 1.3.0): all
four match. The Qwen3-8B NVFP4 file has a BF16 embedding, so the engine runs bf16 activations as it does for any F16 / BF16 file; that costs
KLD 7e-4 to 8e-4 against llama.cpp's f32 activations (as gpt-oss MXFP4's 6.8e-4), and with `--f32-residual` the NVFP4 file is at 2e-6 / 3e-6
(llama.cpp's own CPU backend against its Metal one: 3e-6). The three 2-bit-and-below files are models of 1 to 2 bits, so their PPL is not
informative; their KLD against the reference is. Not run: Q2_0 / PTQ1_0 files with `prism.hadamard.*` metadata (Ternary-Bonsai-2-4B, tritfold-0.6B:
the loader refuses them, see QUANT_LAYOUT.md), the 8B Q2_0 g64 file (refused: Qwen3 `yarn` rope scaling) and an NVFP4 file without `.scale` tensors
(`qikp/Qwen3.5-0.8B-Base-NVFP4-GGUF`; llama.cpp refuses it too). Speed: decode and prefill of the Qwen3-8B NVFP4 file, one run each, f16 K/V for
llama.cpp and bf16 for rustmlx (the F16 store needs f32 activations); the 2-bit and 1-bit files were not timed on real models, only as matvecs
(QUANT_LAYOUT.md).

## What the matrix shows

- **Decode** is at or close to parity where the layouts were ported (Q4_K_M 1.03, Q5_K_M 1.04, Muse Q6_K 0.99 at 64 tokens), lags
  most on Q5_0 (0.86 / 0.72 in the table, whose median was hit by other jobs: on a quiet GPU `bench-decode` gives 71.5 tok/s,
  409 GB/s effective, against 77 for llama.cpp = 0.93; Q5_K_M reads 461 and Q8_0 594 GB/s, so an interleaved Q5_0 layout could
  gain up to about 8 %; not ported, no supported model file uses Q5_0) and on Q6_K / Q8_0 at 8k on Qwen3-8B
  (0.82 / 0.83: attention at depth, not the weights). Muse Q8_0 decode is 0.93 / 0.91 of the best runs (its medians were hit by
  other jobs).
- **Prefill** lags on every type, 0.68 to 0.80 (gpt-oss 0.77): the largest and most uniform gap, the tiled `t1_gguf_mm` GEMM (90% of
  prefill time on Qwen3-8B Q8_0).
- **Q8_0** (task D): dense decode is at the reference kernel's bandwidth (Qwen3-8B Q8_0 63 to 68 tok/s on a quiet GPU, 600 GB/s;
  llama.cpp 67 to 74); nothing to fix there beyond prefill.

## Q4_0: layout decision (task C)

Muse 1.5 Q4_0 decode is 77% dense Q4_0 matvec (`t1_gguf_qmv_act` 40%, `t1_gguf_mm` 37% of GPU time), so the +13 to +27% per-shape
gain of the pair-interleaved row ([QUANT_LAYOUT.md](QUANT_LAYOUT.md), "Q4_0") was worth porting: alternating A/B runs on a quiet GPU,
30.7 to 30.5 ms per token before and 27.5 to 27.9 after at 64 tokens of context (+10%: 32.8 to 36.0 tok/s), 33.2 to 30.0 ms at 8k
(+10%). End-to-end quality: 300 decode steps against the exact tier, mean KL 1.8e-5 (planar build 3.0e-5), top-1 299/300. Gemma 4
26B-A4B Q4_0 (30% dense Q4_0, MoE experts): 104 to 105.5 tok/s, no regression, KL against Exact improved (1.35e-2 to 0.92e-2, a noisy
model: the Fast-vs-Exact distance there is large with or without the change).

## gpt-oss (task B)

The reported gap (80 vs 120 tok/s on the 20B) was mostly machine load: on a quiet GPU the old build decoded at 107 tok/s with a
GPU time of 8.45 ms per token (`bench_decode --timeline`: 12 command buffers, no host stalls). The per-kernel profile put the
loss elsewhere than the MXFP4 matvec:

| (ms per token, 64 / 8192 context) | before | after |
|---|---|---|
| rel-sink attention, 24 nodes | 1.66 / 8.06 (exact three-stage kernels: the Fast prim fell back for Tq < 16) | 0.55 / 2.17 (`t1_attn_rel_sink_decode`, 1024 threadgroups) |
| gathered experts (72 nodes) | 3.1 | 3.1 to 3.5 |
| dense Q8_0 matvecs | 2.0 | 2.0 |
| 144 elementwise + 74 TakeRows + 54 fused + 48 WriteSlice + norms | about 2.4 | about 2.4 |
| decode tok/s, 64 / 8192 | 107 / 63 | 120 / 100.6 |

The gathered MXFP4 kernel is not the lever: standalone on the gpt-oss shapes (`bench_muse_decode 150 moe mxfp4 gptoss`, cold ring)
it reads 527 GB/s for the fused gate+up (llama.cpp's own `mul_mat_id` 529 GB/s on the same shape, measured with a small ggml program)
and 417 GB/s for a single down matrix (llama.cpp 546): about 0.3 ms per token in total. Two attempts at the down kernel (two segments
per lane in flight, `unroll 2`) were slower or equal and were dropped. What remains of the gap to llama.cpp (120 vs 141 at 64 tokens,
100 vs 130 at 8k): about 700 dispatches per token (gpt-oss spends 6 elementwise nodes per layer on the expert biases and the
clamped SwiGLU, each a separate dispatch; a gathered kernel with the bias and the OAI activation in its epilogue would remove about
10 of them per layer), and the rel-sink decode kernel at depth (2.2 ms against about 0.3 ms of K/V bytes). Tested with
`t1_rel_sink_decode_matches_t2_exact`; 300-step KL against the previous build 4.4e-4, top-1 297/300.

## Findings for follow-up

- gpt-oss: fuse the expert bias add and `swiglu_oai` into the gathered kernels (`gpt_oss.rs` `moe_ffn`, `moe_qmv_t1.metal`):
  about 240 fewer dispatches per token; estimated 5 to 8%.
- The rel-sink decode kernel is one simdgroup per key; a two-key-per-lane or tiled variant could approach the K/V bandwidth.
- Inkling 2 gates its rel-sink attention on `t >= 16` (`inkling2/forward.rs:177`): decode could take the new kernel too.
- Q4_K / Q5_K / Q6_K decode kernels use the regrouped `d * (sum(q x) - c * sum(x))`, the form that cancelled for Q4_0 on massive
  activations. Their 300-step KLs were 1e-5 on the measured prompts, but a unit test with a huge activation over a zero weight
  (as `t1_q4_0_decode_does_not_cancel_on_a_massive_activation`) has not been run for them.
- Prefill `t1_gguf_mm` is 0.7 to 0.8 of llama.cpp on every type.
