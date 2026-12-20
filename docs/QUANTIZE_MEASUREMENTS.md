# GGUF quantiser: measurements

How closely the quantiser matches llama.cpp, and the tests and mutation checks behind it. The
algorithms and their derivation are in [QUANTIZE.md](QUANTIZE.md); the safetensors converter's
measurements are in [QUANTIZE_SAFETENSORS.md](QUANTIZE_SAFETENSORS.md).

These measurements cover the first types (Q8_0, Q4_K, Q6_K, Q5_0, Q5_K and the Q4_K_M mix, dense
models) and were taken before the other types and mixes were added; they still hold for those
types. The evidence for the later encoders, mixes and the 3-D imatrix is in
[FP_CONTRACT_GGUF_QUANT_EXT.md](FP_CONTRACT_GGUF_QUANT_EXT.md) and
[FP_CONTRACT_GGUF_QUANT_IQ4_Q2.md](FP_CONTRACT_GGUF_QUANT_IQ4_Q2.md).

## Measurements

### Encoder against the library

The ignored test `reference/tests/gguf_quant_reference.rs` drives `scripts/ggml_quant_harness.c`
linked to the installed `libggml-base`. The corpus has 2880 super-blocks from 12 distributions:
Gaussian-like, uniform, heavy-tailed, one-signed, sparse, constant, f16- and bf16-valued, offset
and spiky, at scales from 3e-5 to 37.

| Type | Blocks | Byte-identical |
|---|---|---|
| Q8_0 | 23,040 | 100% |
| Q4_K | 2,880 | 100% |
| Q6_K | 2,880 | 100% |
| Q5_0 | 23,040 | 100% |
| Q5_K | 2,880 | 100% |
| each of the above with 7 imatrix-like weight sets (rows of 1024) | 7 × the above | 100% |
| weighted Q4_K / Q5_K on the make_qp stress corpus | 20,000 each | 100% |

Those bytes are pinned as hashes in the always-on test `encoder_bytes_are_pinned`.

### Whole model against `llama-quantize`

These whole-model runs were measured on Homebrew llama.cpp 1.1.1 / ggml 1.2.0 (historical). The
reference is now pinned to 1.2.0 (build 13368, `7b923e60a`) / ggml 1.3.0. That version writes
4-dimension tensor infos padded with 1s, and the synthetic opt-in parity tests
(`RUSTMLX_REF_QUANTIZE`) are whole-file identical to it ([QUANTIZE.md](QUANTIZE.md), Reference pin).

The ignored test `rustmlx/tests/gguf_quantize.rs::agrees_with_llama_quantize` used this setup:

- **Input:** `llama-quantize --allow-requantize Qwen3-Embedding-0.6B-Q8_0.gguf f16.gguf F16`, which
  has 310 tensors, 197 of them quantisable (595.7M weights).
- **Comparison:** our tool against `llama-quantize f16.gguf out.gguf <TYPE>`.

| Type | Tensors byte-identical | Whole file identical |
|---|---|---|
| Q8_0 | 310 / 310 | yes (639,150,656 bytes) |
| Q6_K | 310 / 310 | yes (494,876,928 bytes) |
| Q4_K_M | 310 / 310 | yes (396,474,624 bytes) |

The Q4_K_M mix includes Q6_K `token_embd` (tied) and the use_more_bits `attn_v`/`ffn_down` layers.
Because the bytes match, there were no differing blocks and no reconstruction-error differences to
report.

**Speed** (Dec 2026, M3 Ultra, 28 cores, shared machine). The encoder now uses plain IEEE f32
(`reference::ops::ieee`) instead of the flushing GPU-semantics ops. The Qwen3-Embedding-0.6B F16
copy now quantises to Q8_0 in 0.84 s, Q6_K in 1.67 s and Q4_K_M in 2.08 s. That is 0.70 s, 1.2 s
and 1.63 s for `llama-quantize` 1.2.0, whole files identical. With the flushing ops it took 2.2 s,
7.9 s and 16 s. Single-threaded on 256 x 4096 random rows the encoders went from 1.9 to 23.9 Mw/s
(Q4_K), 4.7 to 45.5 (Q6_K) and 2.4 to 31.9 (Q2_K). With an imatrix they went from 1.2 to 14.1
(Q4_K) and 4.7 to 43.1 (Q4_0), and IQ4_XS from 3.1 to 9.6, all with the same bytes. Nothing is
vectorised. Rows are split over `--threads N` (byte-identical for any count); speeding up the per-row encoder is optional polish ([ROADMAP.md](ROADMAP.md#open-items-within-the-shipped-capabilities)): quantising is an offline step.

### Loading our files

Our files are byte-identical to llama.cpp's, so both engines load them. The table compares 20
greedy tokens from rustmlx (`generate --raw --add-special`) and `llama-simple` on the same file
(the file sets `add_eos_token`). The prompts were "The capital of France is", "def fibonacci(n):"
and "Once upon a time, in a small village,".

| File | Identical continuations |
|---|---|
| ours Q8_0 | 3 / 3 |
| ours Q6_K | 3 / 3 |
| ours Q4_K_M | 2 / 3 |
| F16 source | 3 / 3 |

The Q4_K_M miss ("The capital of France is") agrees for 5 tokens and then flips between `Paris`
and `巴黎`. This is the near-tie noted in FP_CONTRACT "GGUF quantisation": llama.cpp's k-quant
matmul on Metal rounds its operands (activations and dequantised weights) to half precision; ours keeps f32
(int8 activation quantisation is llama.cpp's CPU backend, not Metal: see docs/EVAL.md).

### Tests and mutation checks

**Tests:**

- **Known blocks** (`reference::gguf_quant` unit tests): zero, −0 and subnormal rows; Q8_0's `roundf`
  ties, ±127, constant and spike blocks, and the f16-overflow edge; Q4_K constant ±1 and a spike,
  with hand-derived scale bytes; Q6_K constant 1 and a spike (hand-worked bytes, exact
  reconstruction).
- **Error policy:** NaN and ±inf with the index reported, bad lengths, `f32::MAX`, and the weights
  argument.
- **Round-trip bounds:**
  - Q8_0: `|x − ŵ| ≤ d/2 + 127·|d − fp16(d)|` with `d = amax/127`, i.e. ≤ 0.562·d for a normal-f16
    d.
  - Q4_K and Q6_K: every value decodes to the **nearest point of its sub-block's grid**
    (`d·sc·q − dmin·m`, q ∈ 0..=15, or `d·sc·(q − 32)`, q ∈ 0..=63) up to the rounding of the
    division that picks it. So `|x − ŵ| ≤ d·sc/2` inside the grid's range. The range itself, chosen
    by the search, may clip outliers.
  - Relative RMS error on Gaussian-with-outliers rows is below 0.12 (Q4_K) and 0.05 (Q6_K).
- **Determinism:** two runs, and per-row versus whole-tensor calls, give the same bytes. The file
  driver gives the same file for 1 and 3 threads.
- **Weighted and Q5** (unit tests): Q8_0 ignores weights; Q6_K with weights `x²` equals the plain
  Q6_K; zero blocks with any weights; Q4_K constant 1 with uniform weights; subnormal weights read as
  zero; nearest-grid and weighted RMS bounds for weighted Q4_K/Q5_K/Q6_K; Q5_0 hand-worked blocks
  (integers −16..15 with d = 1, sign of ties, the zero block's `d = −0` and quants 16); Q5_K
  constant 1 (all fifth bits set).
- **imatrix files** (`rustmlx::imatrix` unit tests): legacy and GGUF round trips, the weights
  (count 0 → 1, ncall 0 → raw values), refusals (no metadata, a sum without counts, truncation).
  Driver tests: weights per tensor on every row, a missing entry plain, `token_embd` size mismatch
  tolerated, other mismatches and non-finite values refused, the `quantize.imatrix.*` keys.
- **Safetensors** (`rustmlx/tests/hf_to_gguf.rs`): synthetic llama/qwen2/qwen3 directories (two
  shards with an index) convert losslessly with logits bit-identical to the directory on CPU and GPU,
  the converter's key order, types, `[PAD]` tokens, token types, special ids, the permutation row by
  row, the GGUF tokenizer encoding as tokenizer.json does, the fingerprints, and refusals.
- **Driver** (`rustmlx/tests/gguf_quantize.rs`): on a synthetic 8-layer qwen3 it checks the types
  by rule, bytes equal to the encoder's, metadata keys, order and tags, loading, and GPU == CPU
  logits. Relative logit error against the dense model is 0.005 (Q8_0), 0.019 (Q6_K), 0.055
  (Q4_K_M) and 0.078 (pure Q4_K). Fallbacks and errors are also checked, and a failed run removes
  the partial file.

**Mutants.** Each was applied in turn by `mutate.py` (scratch) and caught as listed. "Pinned" means
the pinned-hash test failed. The last column is the share of blocks that differed from llama.cpp on
the 2880-super-block corpus.

| Mutant | Caught by | vs llama.cpp |
|---|---|---|
| Q8_0 scale `amax/128` | known blocks, round-trip bound, pinned | 23039/23040 blocks |
| Q8_0 rint instead of roundf | known blocks, pinned | 7 |
| Q8_0 quants from the f16-rounded d | pinned | 7558 |
| Q4_K search 0..20 (off by one) | pinned | 45 |
| Q4_K `sum_x2` fused | pinned | 7 |
| Q4_K `sum_x` unfused | pinned | 8 |
| Q4_K `D` unfused | pinned | 29 |
| Q4_K `diff` unfused | pinned | 19 |
| Q4_K search keeps the initial min | pinned | 2068 |
| Q4_K `av_x` without sqrt | pinned | 2517 |
| Q4_K 6-bit code capped at 62 | known blocks, pinned | 2880 |
| Q4_K zero-d sub-block L reset to 0 | pinned | 40 |
| Q6_K search −8..=9 (off by one) | pinned | 1287 |
| Q6_K `iscale = −127/max` | known blocks, pinned | 2880 |
| Q6_K `sumlx` unfused | pinned | 89 |
| Q6_K `>=` in the acceptance test | pinned | 383 |
| Q6_K weights \|x\| instead of x² | pinned | 2566 |
| `nearest_int` ties away from zero | `constants`, pinned | 201 (Q4_K) |
| Q4_K / Q6_K candidate grid unfused | **survives**: an equivalent form | 0 (also 0 on the real Q4_K_M model) |

**Weighted (imatrix) and Q5 mutants** (`mutate_w.py`, `mutate_q5.py`, scratch). "vs llama.cpp" is the
number of differing blocks over the 7 weight sets of the harness corpus (and the 20,000-block
make_qp stress corpus):

| Mutant | Caught by | vs llama.cpp |
|---|---|---|
| make_qkx3 36 → 35 steps | pinned | 1136 |
| make_qkx3 rmin −1 | pinned | 7929 |
| make_qkx3 rdelta 0.1 | pinned | 11471 |
| make_qkx3 `sum_x` unfused | pinned | 435 |
| `sigma2` without the 2 | pinned | 15654 |
| weight `sigma2 + x²` unfused | pinned | 246 |
| weight without the sqrt | pinned | 17883 |
| weight ignores the imatrix | pinned | 15768 |
| make_qp uniform weights | pinned | 6461 |
| make_qp refinement off | pinned | 2995 |
| make_qp 4 refinement rounds | pinned | 2 |
| make_qp search −3..=3 | pinned | 739 |
| make_qp `>=` in the refinement test | pinned | 198 |
| make_qp `sumlx` unfused | pinned | 18 |
| make_qp `slx` unfused | pinned | 23 |
| make_qp nmax 62 | `weighted_known_blocks`, pinned | 20022 |
| weighted Q6_K ignores the imatrix | `weights_identities`, pinned | 19934 |
| weighted Q6_K weights `qw·x²` | `weights_identities`, pinned | 19913 |
| Q5_0 last of equal magnitudes | `q5_known_blocks`, pinned | not counted |
| Q5_0 `+ 16.0` | pinned | not counted |
| Q5_0 `d = max/16` | `q5_known_blocks`, `zero_rows`, pinned | not counted |
| weighted Q5_0 `sum_x2` unfused | pinned | not counted |
| weighted Q5_0 `sigma2` per block | pinned | not counted |
| weighted Q5_0 weight unfused | pinned | not counted |
| weighted Q5_0 nmax 15 | pinned | not counted |
| Q5_K rmin −1 / nstep 14 | pinned | not counted |
| Q5_K `qh` bits swapped | `q5_known_blocks`, grid test, pinned | not counted |
| weighted Q5_K nmax 15 | grid test, pinned | not counted |
| make_qkx3 search `nearest_int(v)` clamped | **survives**: equivalent (same integer on the search's range) | 0 |
| make_qp no early stop | **survives**: equivalent (a round without change repeats) | 0 |
| make_qp `>=` in the candidate search | **survives**: equal errors mean equal L, so the same codes | 0 |
| make_qp `e` unfused; `x·(sl2/slx)` | **survive**: unobservable on 40,160 blocks incl. the stress corpus; the disassembly is the evidence | 0 |
| weights not flushed | **survives**: equivalent (every `ops` primitive applies DAZ) | 0 |
| Q5_0 `round(x·id + 16)` for `trunc(x·id + 16.5)` | **survives**: equal except on rounding of the 16.5 add | 0 |
| weighted Q5_K without `MIN(63, ·)` | **survives**: make_qp's codes never exceed 63 | 0 |

### With an imatrix

The imatrix came from `llama-imatrix -m f16.gguf -f calib.txt -c 256 --no-ppl` on 1,662 tokens of
mixed prose, code and multilingual text (6 chunks, 196 entries), saved as GGUF and as `.dat`.

| Run | Whole file identical to `llama-quantize --imatrix` |
|---|---|
| Q8_0, GGUF imatrix | yes (639,150,848 bytes) |
| Q6_K, GGUF imatrix | yes (494,877,120 bytes) |
| Q4_K_M, GGUF imatrix | yes (396,474,816 bytes) |
| pure Q4_K (`--pure`), GGUF imatrix | yes |
| Q4_K_M, legacy `.dat` imatrix | yes |

196 of the 197 quantised tensors used imatrix weights; `token_embd.weight` (no entry) did not, as
in llama.cpp. Ignored test: `rustmlx/tests/gguf_quantize.rs::agrees_with_llama_quantize_imatrix`.

### Q5_0, Q5_K, the 70B rule and the fallback

`plan_70b_rule_and_fallbacks` (always on) checks the types; the ignored
`rule_70b_and_q5_0_fallback_agree_with_llama_quantize` builds synthetic models with tiny dims
(embedding 256, feed-forward 288 so that `ffn_down` rows fall back) and compares whole files with
`llama-quantize`, plain, `--pure` and with a rustmlx-written imatrix:

| Model | Q4_K_M attn_v | Whole files identical |
|---|---|---|
| llama, 80 layers, GQA (70B) | Q5_K (40), Q6_K (40) | 3 / 3 |
| qwen2, 80 layers (70B) | Q5_K (40), Q6_K (40) | 3 / 3 |
| llama, 80 layers, no GQA (65B) | Q4_K, Q6_K | 3 / 3 |
| qwen3, 80 layers | Q4_K, Q6_K | 3 / 3 |
| llama, 8 layers | Q4_K, Q6_K | 3 / 3 |

Every model has 40 or 80 Q5_0 `ffn_down` tensors (Q4_K fallback) and, under Q4_K_M, 40 Q8_0 ones
(Q6_K fallback).

## Reproducing

```sh
# encoder against the installed ggml-base
cc -O2 -o /tmp/qh scripts/ggml_quant_harness.c -L"$(brew --prefix ggml)/lib" -lggml-base -Wl,-rpath,"$(brew --prefix ggml)/lib"
RUSTMLX_GGML_QUANT_HARNESS=/tmp/qh cargo test --release -p reference --test gguf_quant_reference -- --ignored --nocapture
# whole model
llama-quantize --allow-requantize model-Q8_0.gguf /tmp/f16.gguf F16
for t in Q8_0 Q6_K Q4_K_M; do llama-quantize /tmp/f16.gguf /tmp/llama_$t.gguf $t; done
RUSTMLX_QUANT_SRC=/tmp/f16.gguf RUSTMLX_QUANT_REF_Q8_0=/tmp/llama_Q8_0.gguf RUSTMLX_QUANT_REF_Q6_K=/tmp/llama_Q6_K.gguf \
  RUSTMLX_QUANT_REF_Q4_K_M=/tmp/llama_Q4_K_M.gguf cargo test --release -p rustmlx --test gguf_quantize -- --ignored --nocapture
# with an imatrix
llama-imatrix -m /tmp/f16.gguf -f calib.txt -o /tmp/imatrix.gguf -c 256 --no-ppl
for t in Q8_0 Q6_K Q4_K_M; do llama-quantize --imatrix /tmp/imatrix.gguf /tmp/f16.gguf /tmp/im_$t.gguf $t; done
RUSTMLX_QUANT_SRC=/tmp/f16.gguf RUSTMLX_IMATRIX=/tmp/imatrix.gguf RUSTMLX_QUANT_REF_IM_Q4_K_M=/tmp/im_Q4_K_M.gguf \
  cargo test --release -p rustmlx --test gguf_quantize agrees_with_llama_quantize_imatrix -- --ignored --nocapture
# 70B rule and Q5_0 fallback (synthetic 80-layer models)
RUSTMLX_REF_QUANTIZE=$(which llama-quantize) cargo test --release -p rustmlx --test gguf_quantize rule_70b -- --ignored --nocapture
# safetensors: convert_hf_to_gguf.py in a throwaway venv (transformers 4.57.6, torch, llama.cpp's gguf-py)
python convert_hf_to_gguf.py <dir> --outtype f16 --outfile /tmp/theirs.gguf
RUSTMLX_HF_DIR=<dir> RUSTMLX_HF_GGUF_F16=/tmp/theirs.gguf cargo test --release -p rustmlx --test hf_to_gguf -- --ignored --nocapture
# name / model-card metadata oracle (gguf-py from a llama.cpp checkout; PyYAML, numpy)
PYTHONPATH=<llama.cpp>/gguf-py python scripts/gen_hf_metadata_fixtures.py crates/rustmlx/tests/fixtures
cargo test --release -p rustmlx --lib agrees_with_gguf_py -- --nocapture
```
