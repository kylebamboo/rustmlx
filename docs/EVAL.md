# Output quality: perplexity and KL divergence against llama.cpp

rustmlx reads llama.cpp's GGUF weights bit for bit (docs/QUANTIZE.md), so on the same file the two
engines differ only in their forward arithmetic. This page measures how much that matters, with
llama.cpp's own yardstick, `llama-perplexity`, reproduced exactly by the `eval_ppl` example.

- [How llama-perplexity works](#how-llama-perplexity-works): chunking, PPL, the KL base file, statistics
- [The eval_ppl example](#the-eval_ppl-example): usage and file formats
- [Setup](#setup): models, corpus, commands
- [Results](#results): PPL agreement, the comparison table, cross-tool checks
- [What each engine computes in](#what-each-engine-computes-in)
- [Conclusions and open issues](#conclusions)

## How llama-perplexity works

Read from `tools/perplexity/perplexity.cpp` at the installed version (Homebrew llama.cpp, build
12977, commit 1579b02), plus the disassembly of the installed binary where float contraction
matters. Only the default perplexity mode and the KL-divergence mode are covered; `--ppl-stride`,
HellaSwag, Winogrande and multiple choice are out of scope.

### Tokens and chunks

1. The corpus (`-f FILE`) is read whole; **one** trailing `\n` is dropped (`common/arg.cpp`).
2. It is tokenised in one piece with `add_special = true`, `parse_special = false`: a BOS is
   prepended if the vocabulary's `add_bos` is set. The tool **asserts that `add_eos` is off**:
   GGUF files that set `tokenizer.ggml.add_eos_token` (e.g. Qwen3-Embedding) abort with
   `GGML_ASSERT(!llama_vocab_get_add_eos(vocab))` unless run with
   `--override-kv tokenizer.ggml.add_eos_token=bool:false`.
3. `n_ctx` is `-c` (default **512**). At least `2·n_ctx` tokens are required. The number of chunks is
   `n_chunk = min(--chunks, ⌊tokens / n_ctx⌋)` (all if `--chunks` is absent); the tail is dropped.
4. Chunk `i` is tokens `[i·n_ctx, (i+1)·n_ctx)`, evaluated from an **empty KV cache** (chunks
   do not see each other). If `add_bos`, the chunk's **first token is replaced** (not
   prepended) by BOS. Position 0 is never a target, so the substitution changes context only.
5. With `first = n_ctx/2`, the logits of positions `first … n_ctx−2` are scored against the
   tokens at `first+1 … n_ctx−1`: **`n_ctx − 1 − first` tokens per chunk** (255 for 512). The first
   half only provides context, so every scored token sees at least 256 tokens.
6. Batching: `n_seq = n_batch / n_ctx` chunks go into one `llama_decode` as separate sequences
   (default `-b 2048` → 4 chunks; physical `-ub 512`). This changes nothing per row: `-b 512`
   (`n_seq = 1`) gives the identical PPL (995.1636 both ways on the F16 file below).

### PPL and its uncertainty

Per scored token (`log_softmax(n_vocab, logits, tok)`):

- `max` is the f32 maximum of the row; `sum_exp = Σ expf(l_i − max)` accumulated in **double**
  (each `expf` in f32).
- PPL mode: `nll = −(double(l_tok − max) − log(sum_exp))` (the subtraction `l_tok − max` in f32, the
  rest in double).
- When `--kl-divergence-base` is given in PPL mode (writing the base file), the NLL comes from the
  coding function instead and is computed in **f32**: `max + float(log(sum_exp)) − l_tok`.
- Accumulation: `nll += v`, `nll2 += v·v` in double (the binary fuses the latter into an FMA),
  over threads in nondeterministic order (only the last bits of a double change).
- After each chunk: `[i]exp(nll/count)`. Final: `PPL = exp(nll/N)`, uncertainty
  `PPL · sqrt((nll2/N − (nll/N)²) / (N − 1))`, the standard error of the mean NLL carried through
  `exp`. Printed `Final estimate: PPL = %.4f +/- %.5f`.

### The KL-divergence base file (`--kl-divergence-base FILE`)

Written by PPL mode when `--kl-divergence-base` is given without `--kl-divergence`; read by
`--kl-divergence`, which then takes **tokens, n_ctx and the chunk count from the file** (no `-f`
needed). Little-endian, no padding:

| offset | type | content |
|---|---|---|
| 0 | 8 bytes | magic `_logits_` |
| 8 | i32 | `n_ctx` (per sequence) |
| 12 | i32 | `n_vocab` (the vocabulary's token count, `llama_vocab_n_tokens`) |
| 16 | i32 | `n_chunk` |
| 20 | i32 × `n_chunk·n_ctx` | the evaluation tokens (original ones, no BOS substitution) |
| … | rows | per chunk, `n_ctx − 1 − n_ctx/2` rows of `nv = 2·⌈n_vocab/2⌉ + 4` u16 words |

Each row codes the log-probabilities of one position:

- `max`, `min` of the logits; `min = max(min, max − 16)` (a 16-nat window);
  `lse = float(log(Σ expf(l − max)))`; `min_log_prob = min − max − lse`; `scale = (max − min)/65535`.
- Words 0–1: `scale` (f32), words 2–3: `min_log_prob` (f32).
- Words 4…: `q_i = nearest_int((l_i − min)/scale)` (computed as `inv_scale·(l_i − min)`, rounded half
  to even by ggml's `+ 1.5·2²³` trick) if `l_i > min`, else 0. Padding words are 0.
- Decoded log-prob: `scale·q_i + min_log_prob` (an FMA in the binary). Anything below the window
  reads back as `min_log_prob`.

Size: `2·nv` bytes per scored token, about **78 MB per 512-chunk** for a 152k vocabulary (the full
WikiText-2 test set, 584 chunks, would be 45 GB). Cap it with `--chunks`.

Coding error: each log-prob is off by up to `scale/2` (≈1.2·10⁻⁴ for a full 16-nat window), so the
decoded distribution no longer sums to exactly 1. A model scored against a base made from its own
logits gets a KLD of order 10⁻⁵, of either sign (−0.000015 for rustmlx's F16 logits, whose values lie
on a 1/128 grid and alias with the code step; under 5·10⁻⁷ for llama.cpp's f32 logits). An absolute
KLD under ~2·10⁻⁵ therefore carries a format offset of its own size. The offset belongs to the base
file, so differences between models scored against the same base remain meaningful.

### KL-divergence mode (`--kl-divergence`)

Per scored token, with the model's f32 logits `l` and the decoded base row `b`
(`log_softmax(..., base_log_prob, tok, kld)`):

- `max`, `imax` (first index of the maximum), `lse = float(log(Σ expf(l − max)))` in double then f32.
- `nll = max + lse − l_tok` (f32); `nll_base = −(scale·q_tok + min_log_prob)` (fused).
- **KLD** `= Σ_{i: b_i > −16} expf(b_i)·(b_i − l_i + (max + lse))`: KL(base ‖ model), each term in
  f32, summed in double, entries below −16 nats skipped.
- **Same top p**: `imax == argmax_i b_i` (first index; ties are rare but resolve to the lowest id).
- **Δp** `= expf(−nll) − expf(−nll_base)`: the change in the probability of the actual next token.
- Accumulated: `Σnll, Σnll², Σnll_base, Σnll_base², Σnll·nll_base, Σkld, Σkld², ΣΔp, ΣΔp², ΣΔp⁴`,
  `max|Δp|`, same-top count, count; per-token KLD and Δp kept for percentiles.

Statistics (`mean_and_uncertainty(sum, sum2, n)` = mean and `sqrt((sum2/n − mean²)/(n−1))`, 0 for
n ≤ 10; nothing is printed for fewer than 100 tokens):

- `Mean PPL(Q)`, `Mean PPL(base)` ± `PPL·σ`; `Cor(ln PPL(Q), ln PPL(base))` from the covariance
  of the two NLL means; `Mean ln(PPL(Q)/PPL(base))` ± `sqrt(σ_Q² + σ_b² − 2·cov)`; their `exp`, and
  `PPL(Q) − PPL(base)` ± `sqrt(u_Q² + u_b² − 2·PPL_Q·PPL_b·cov)`.
- `Mean KLD` ± standard error; maximum, 99.9/99/95/90 %, median, 10/5/1/0.1 % and minimum of the
  sorted per-token KLDs (linear interpolation at `fraction·(n − 1)`, in f32; the median averages the
  two middle values for even n).
- `Mean Δp` ± standard error and the same percentiles plus 75/25 %.
- `RMS Δp = sqrt(mean Δp²)` ± `0.5/RMS · σ(Δp²)`.
- `Same top p = n_same/n` ± `sqrt(p(1 − p)/(n − 1))`.

Note that `PPL(base)` is computed from the **coded** base: target tokens below the 16-nat window are
read back as `min_log_prob`, which caps their NLL at `16 + lse`. For a model with a heavy tail of
improbable targets this biases PPL(base) low (890.87 here, against 995.16 for the same logits in PPL
mode). PPL(Q) is computed from the real logits, so the "ratio" rows compare unlike quantities on
such models. KLD and same-top are unaffected (the window cut drops terms of weight < e⁻¹⁶).

### What is cheap to match exactly

| quantity | matched | how |
|---|---|---|
| tokens, chunks, scored positions | **exactly** | same rule; with `--tokens-from`/`--kl-divergence` the tokens are read from llama's own file. Tokenising wiki.test.raw ourselves gives the same tokens: the 10 240 stored in both engines' base files compare equal byte for byte |
| per-token NLL, PPL, uncertainty formulas | exactly, given the same logits | same precision per operation, same FMAs as the binary |
| base-file bytes | exactly, given the same logits | same coding, rounding and FMA placement; our files load in `llama-perplexity` |
| KLD, Δp, same top, percentiles | exactly, given the same logits and base | same; only the double sums' order differs (threads) |
| the logits | no | different engines (see below); this is what is being measured |

## The eval_ppl example

`crates/rustmlx/examples/eval_ppl/` (`main.rs` drives a model; `metrics.rs` is the engine-free
replica of the tool's arithmetic and file format, unit-tested by `tests/eval_metrics.rs`).

```
cargo run --release -p rustmlx --example eval_ppl -- -m MODEL.gguf -f wiki.test.raw [-c 512] [--chunks N]
    [--kl-divergence-base FILE [--kl-divergence]] [--save-logits FILE] [--logits FILE] [--tokens-from FILE] [--cpu]
    [--exact|--t2] [--f32-residual]
```

- **Execution mode:** like the other inference CLIs, `eval_ppl` (`rustmlx eval-ppl`) defaults to
  `ExecMode::Fast` (the T1 `simdgroup_matrix` kernels, not equal to the reference). `--exact` / `--t2`
  selects the bit-exact T2 path; `--cpu` always runs the reference. Every result on this page was
  measured on the T2 path, before Fast became the default, so reproduce it with `--exact`. The only
  Fast-vs-Exact quality figure in the docs is README's (Qwen3-8B `Q4_K_M`, 1 020 tokens:
  `|ΔPPL| = 0.00034`, KLD `7.24e-7`, 100 % same top-1).
- `--f32-residual`: an F16/BF16 file with an f32 residual stream (see "Open issues").

- Without `--kl-divergence`: PPL, printed as llama does (`[i]ppl,` per chunk, then
  `Final estimate: PPL = … +/- …`). `--kl-divergence-base FILE` additionally **writes llama's base
  format**, which `llama-perplexity --kl-divergence` accepts.
- With `--kl-divergence --kl-divergence-base FILE`: scores the model against a base file in **either
  format** and prints llama's full statistics block. Tokens and chunking come from the file.
- `--save-logits FILE` writes **our format** (`RXLOGIT1`): the same 20-byte header and token list
  as llama's (magic `RXLOGIT1` instead of `_logits_`), then the raw **f32 logits** of the scored
  positions, `n_vocab` per row: lossless, twice the size. Used as a base it gives llama's statistics
  (the rows are coded in memory exactly as llama would code them) plus an **exact** block: KL over
  the whole vocabulary in f64 from unquantised log-probs, and top-1 agreement.
- `--logits FILE` scores saved logits (either format; llama's are decoded) instead of running a
  model, so any engine's logits can be scored against any engine's base.
- `--tokens-from FILE` takes tokens, `n_ctx` and chunks from a saved file in PPL mode.
- Tokenising `-f` follows llama-perplexity: `Tokenizer::encode_with(text, false, false)`
  (`parse_special` off: the text of a control token such as `<|endoftext|>` or `<|im_start|>` is
  plain text, and only user-defined tokens such as Qwen3's `<think>` are split out; checked
  against `llama-tokenize --no-parse-special`, `tests/gguf_tokenizer.rs`), then BOS by the
  tokenizer's own rule (`Tokenizer::adds_bos`: `tokenizer.ggml.add_bos_token`, else the
  pre-tokenizer's default, true for Llama 3). The GGUF tokenizer is built only in this mode; with
  `--kl-divergence` or `--tokens-from` the tokens come from the file and only the BOS rule
  (`Tokenizer::gguf_bos`) is read, so a vocabulary we cannot tokenise still works there.
- `--chunks` must be at least 1 (checked before anything runs, in every mode).
- The model runs one forward per chunk (`hidden_states`) and projects only the scored rows to logits;
  the output projection is per row, so these are the full forward's bits.

## Setup

**Models** (scratch files, not committed):

```
llama-quantize --allow-requantize Qwen3-Embedding-0.6B-Q8_0.gguf f16.gguf F16
llama-quantize --allow-requantize f16.gguf f32.gguf F32
for t in Q8_0 Q6_K Q4_K_M Q3_K_M Q2_K; do llama-quantize f16.gguf $t.gguf $t; done
```

- The only small GGUF on hand is **Qwen3-Embedding-0.6B-Q8_0**. The "F16" base is therefore the
  Q8_0 weights upcast (exact), and "F32" is the same values widened again: a common base for both
  engines, but not the original model's full-precision weights.
- It is an **embedding fine-tune** of Qwen3-0.6B: its language-model head (tied embeddings) was not
  trained for next-token prediction, so absolute PPL is high (~1000) and it is unusually sensitive
  to quantisation (Q4_K_M has a mean KLD of 0.41, ten times what a chat model shows). Engine-to-engine
  comparisons on identical weights still hold; absolute numbers do not transfer to other models.
- SHA-256: f16.gguf `c94c09d3…7e8b`, f32.gguf `158f6626…f2dd5`, Q8_0 `3e5fd2da…23f1`,
  Q6_K `7dec15da…fd6`, Q4_K_M `62945ecc…9e42`, Q3_K_M `8a6ed6f4…aa44`, Q2_K `a4775fcb…efbc6`
  (llama-quantize from Homebrew build 12977).

**Corpus:** WikiText-2 raw, test split, from the URL in perplexity.cpp's own comment:
`https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip`
(zip SHA-256 `ef7edb566e3e2b2d31b29c1fdb0c89a4cc683597484c3dc2517919c615435a11`;
`wikitext-2-raw/wiki.test.raw`, 1 290 590 bytes, SHA-256
`173c87a53759e0201f33e0ccf978e510c2042d7f2cb78229d9a50d79b9e7dd08`). It tokenises to 299 079 tokens.
**`-c 512 --chunks 20`**: 20 chunks, 5 100 scored tokens. A base file is then 1.5 GB (llama format)
or 3.1 GB (ours).

**Commands** (`OV=tokenizer.ggml.add_eos_token=bool:false`; `rx` = `target/release/examples/eval_ppl --exact`):

```
# bases
llama-perplexity -m f32.gguf -f wiki.test.raw -c 512 --chunks 20 --kl-divergence-base L_f32.kld --override-kv $OV
rx               -m f32.gguf -f wiki.test.raw -c 512 --chunks 20 --kl-divergence-base R_f32.kld --save-logits R_f32.rxl
# each quantised file Q, each engine, each base
llama-perplexity -m Q.gguf --kl-divergence-base L_f32.kld --kl-divergence --override-kv $OV   # llama vs llama
llama-perplexity -m Q.gguf --kl-divergence-base R_f32.kld --kl-divergence --override-kv $OV   # llama vs rustmlx
rx               -m Q.gguf --kl-divergence-base R_f32.rxl --kl-divergence                      # rustmlx vs rustmlx (+ exact)
rx               -m Q.gguf --kl-divergence-base L_f32.kld --kl-divergence                      # rustmlx vs llama
```

## Results

All numbers: WikiText-2 test, `-c 512`, 20 chunks, 5 100 scored tokens, M3 Ultra, rustmlx on the
GPU, llama.cpp Metal with its defaults (flash attention auto → on, f16 KV cache, `-b 2048`).

### PPL agreement on identical weights

| run | PPL ± uncertainty | vs llama.cpp |
|---|---|---|
| llama.cpp, f16.gguf | 995.1636 ± 72.39296 | |
| llama.cpp, f32.gguf | 995.1636 ± 72.39296 | identical (the base files are byte-identical, see below) |
| rustmlx, f32.gguf | 995.2569 ± 72.40079 | +0.009 % |
| rustmlx, f16.gguf | 995.3703 ± 72.40836 | +0.021 % |
| llama.cpp / rustmlx f16.gguf, first 4 chunks | 852.9372 / 852.8409 | −0.011 % |

The PPLs agree to **four significant digits** (995.2 against 995.3 and 995.4); the gap is 0.3 % of
the statistical uncertainty. The tokens are identical: our tokenizer produced the same 10 240
tokens as llama.cpp (the token sections of both engines' base files compare equal), and the KL runs
read the tokens from the base file anyway.

The remaining gap is arithmetic, and llama.cpp is not the more precise side: rustmlx on f32.gguf
computes in f32 throughout, while llama.cpp's matmuls round both operands to half (see
[What each engine computes in](#what-each-engine-computes-in)). Engine against engine on the same
F32 file, KLD is **0.000008** (top-1 agreement 99.90 %, RMS Δp 0.068 %), the same in both directions
and in both tools.

### The comparison table

Two bases, both on the same weights: **rustmlx F32** (`R_f32.rxl`: f32 arithmetic throughout, the
closest we have to the exact model output) and **llama.cpp F32** (`L_f32.kld`; llama.cpp's F32 and
F16 runs give byte-identical files, so this is also its F16 base). Every engine and file is scored
against both. "Against the other engine's base" goes through the other tool's file:
`llama-perplexity --kl-divergence` reading `R_f32.kld` (written by `eval_ppl`), and `eval_ppl`
reading `L_f32.kld`.

| file | engine | PPL | KLD vs rustmlx F32 | KLD vs llama.cpp F32 | top-1 vs rustmlx F32 | top-1 vs llama.cpp F32 | RMS Δp vs rustmlx F32 | RMS Δp vs llama.cpp F32 |
|---|---|---|---|---|---|---|---|---|
| F32 | rustmlx | 995.26 ± 72.40 | 0 | 0.000008 ± 0.000001 | 100 % | 99.90 % | 0 | 0.068 % |
| F32 | llama.cpp | 995.16 ± 72.39 | 0.000008 ± 0.000001 | 0 | 99.90 % | 100 % | 0.068 % | 0 |
| F16 | rustmlx | 995.37 ± 72.41 | 0.000057 ± 0.000001 | 0.000063 ± 0.000002 | 99.55 % | 99.61 % | 0.133 % | 0.156 % |
| F16 | llama.cpp | 995.16 ± 72.39 | 0.000008 ± 0.000001 | 0 | 99.90 % | 100 % | 0.068 % | 0 |
| Q8_0 | rustmlx | 995.33 ± 72.41 | **0.000003** ± 0.000000 | 0.000011 ± 0.000000 | **99.88 %** | 99.86 % | **0.032 %** | 0.064 % |
| Q8_0 | llama.cpp | 995.24 ± 72.40 | 0.000008 ± 0.000000 | 0.000010 ± 0.000001 | 99.84 % | 99.78 % | 0.042 % | 0.067 % |
| Q6_K | rustmlx | 1008.11 ± 73.32 | 0.046541 ± 0.000994 | 0.046614 ± 0.001005 | 88.24 % | 88.33 % | 3.509 % | 3.520 % |
| Q6_K | llama.cpp | 1007.59 ± 73.27 | 0.046575 ± 0.000996 | 0.046649 ± 0.001007 | 88.24 % | 88.33 % | 3.508 % | 3.519 % |
| Q4_K_M | rustmlx | 1107.72 ± 80.44 | **0.408160** ± 0.007954 | **0.408159** ± 0.007960 | 67.24 % | 67.28 % | 9.518 % | 9.516 % |
| Q4_K_M | llama.cpp | 1113.39 ± 80.88 | 0.410216 ± 0.008020 | 0.410216 ± 0.008026 | 67.22 % | 67.25 % | 9.533 % | 9.531 % |
| Q3_K_M | rustmlx | 859.82 ± 59.38 | **1.285240** ± 0.017411 | **1.285257** ± 0.017413 | 46.53 % | 46.55 % | 15.989 % | 15.988 % |
| Q3_K_M | llama.cpp | 866.87 ± 59.90 | 1.287784 ± 0.017446 | 1.287799 ± 0.017448 | 46.31 % | 46.33 % | 16.025 % | 16.024 % |
| Q2_K | rustmlx | 4007.70 ± 246.66 | 5.199961 ± 0.039268 | 5.200084 ± 0.039268 | 13.65 % | 13.65 % | 29.378 % | 29.378 % |
| Q2_K | llama.cpp | 4006.90 ± 246.59 | **5.198919** ± 0.039260 | **5.199041** ± 0.039260 | 13.72 % | 13.72 % | 29.376 % | 29.376 % |

The exact f64 KLD against the unquantised rustmlx base (our format's extra block) is within
3·10⁻⁴ relative of the llama-style figure in every rustmlx row (Q6_K 0.046554, Q4_K_M 0.408271,
Q3_K_M 1.285233, Q2_K 5.199415): the 16-nat cut-off and the u16 coding barely move the mean.

Each engine against **its own F16 base** (the task's original setup) gives the same picture for the
quantised files, except that rustmlx's F16 base is itself an f16-activation run: Q8_0 then scores
0.000046 (rustmlx vs rustmlx F16) against 0.000010 (llama.cpp vs llama.cpp F16), because the base,
not the quantised run, carries the error. That is why the table uses F32 bases.

The "±" are llama's standard errors of each mean. They describe the corpus sample, not the
difference between the two engines, which see the same tokens; that needs a paired comparison.

**Paired, per token.** Each engine's quantised logits were saved in llama's u16 format and scored by
`eval_ppl --logits … --per-token` against the rustmlx F32 base, so both pass through the same
lossy decoding. It shifts both by the same few 10⁻⁴ (more at Q2_K), so only the differences are
meaningful here:

| file | KLD rustmlx | KLD llama.cpp | llama.cpp − rustmlx (paired ± s.e.) | tokens where rustmlx is closer |
|---|---|---|---|---|
| F16 | −0.000260 | −0.000309 | −0.000049 ± 0.000002 | 240 / 5100 |
| Q8_0 | −0.000314 | −0.000310 | **+0.000004 ± 0.0000004** | 3858 / 5099 |
| Q6_K | 0.046464 | 0.046499 | +0.000035 ± 0.000019 | 2664 / 5100 |
| Q4_K_M | 0.412083 | 0.414195 | **+0.00211 ± 0.00034** | 2722 / 5100 |
| Q3_K_M | 1.304248 | 1.306880 | **+0.00263 ± 0.00041** | 2807 / 5100 |
| Q2_K | 5.416362 | 5.415099 | −0.00126 ± 0.00023 | 2404 / 5100 |

**Engine against engine on the same quantised file** (rustmlx's live logits against llama.cpp's
base file of that same file): KLD 0.000063 (F16), 0.000010 (Q8_0), 0.000011 (Q6_K), **0.000594**
(Q4_K_M), 0.000590 (Q3_K_M), 0.000052 (Q2_K). Files with Q4_K tensors differ ~50× more between the
engines than Q6_K and Q8_0 files.

### llama.cpp's own tool scoring rustmlx's logits

`llama-perplexity --kl-divergence` always computes the model side itself, so it cannot score our
quantised logits against its F16 base directly. It can score them the other way round: we wrote
rustmlx's Q4_K_M logits in llama's base format, and `llama-perplexity -m f32.gguf
--kl-divergence-base <that file> --kl-divergence` ran llama.cpp's F32 model against them, i.e.
KL(Q4_K_M ‖ F32) instead of KL(F32 ‖ Q4_K_M). Likewise with llama.cpp's own Q4_K_M logits:

| base file (Q4_K_M logits) | model run | scored by llama-perplexity | scored by eval_ppl |
|---|---|---|---|
| rustmlx's | F32 (each tool's own engine) | **0.410697** ± 0.007820 | 0.410702 ± 0.007815 |
| llama.cpp's | F32 (each tool's own engine) | 0.413059 ± 0.007932 | 0.413063 ± 0.007927 |

llama.cpp's own tool loads our file, and by its own measure rustmlx's Q4_K_M output is closer to
the full-precision model than llama.cpp's (by 0.0024, the same direction and size as the paired
forward-KL result). The two tools agree to 5·10⁻⁶ on each line; the residue is the two engines' F32
runs, which are 0.000008 apart.

### GPU against CPU

The CPU stream is rustmlx's scalar reference: about 40 minutes per 512-token chunk on the F16 file,
so it was run on a few chunks only. Each run saved all scored logits with `--save-logits`, and the
saved files were compared byte for byte with the GPU's (the T2 path, `--exact`; the Fast default is
not expected to match):

| file | setting | result |
|---|---|---|
| f32.gguf, f16.gguf, Q4_K_M.gguf | `-c 64 --chunks 2` (62 rows × 151 669 logits each) | **identical bits**, CPU = GPU |
| f16.gguf | `-c 512 --chunks 2` (510 rows, 309 MB of logits; 80 min on the CPU) | **identical bits** (same SHA-256 as the GPU file's first two chunks); PPL 776.2955 ± 175.36187 on both |

### NVIDIA Nemotron-3 Nano 30B-A3B (`nemotron_h_moe`, llama.cpp master of 2026-12-19)

`unsloth/Nemotron-3-Nano-30B-A3B-GGUF`, `Nemotron-3-Nano-30B-A3B-Q4_K_M.gguf` (24 574 373 664 bytes: Q5_0 / Q8_0 /
Q5_1 experts and Q4_K / Q5_0 Mamba projections in Unsloth's mix), the README text corpus, `-c 512 --chunks 12`
(3 060 scored tokens), base file written by `llama-perplexity`, both engines on the same Metal GPU
(Fast is the default tier, Exact is `--exact`; the K/V cache of its 6 attention layers is bf16 by default).

| llama.cpp PPL | rustmlx Fast PPL | rustmlx Exact PPL | mean KLD Fast / Exact | same top p Fast / Exact | max KLD Fast / Exact |
|---|---|---|---|---|---|
| 12.3913 +/- 0.703 | 12.3707 | 12.3756 | 0.00363 / 0.00315 | 97.52 % / 97.45 % | 0.518 / 0.113 |

PPL ratio 0.998 / 0.999 (inside the +/- 0.7 uncertainty). The KLD is several times the gpt-oss figures:
this is a 4-bit file whose Mamba2 scan and gating are f32 here and in the reference, but whose K/V rows,
`exp` / `softplus` / `silu` and half-precision tile arithmetic differ between the engines (not isolated further). Peak memory footprint of the
`eval-ppl` run 27.2 GB (6.1 GB resident, the rest memory-mapped weights).

A tiny random model (hidden 64, 9 blocks; the GGUF reference's converter) against a float64 PyTorch
reference of the Hugging Face slow path: every block's residual and the logits agree to 2e-5
(`tests/nemotron_h/ref_files.rs`); GPU == CPU bit for bit.

Speed, `bench-decode 64 128` and `bench-prefill 512,2048 1` x3 against `llama-bench -r 3`, tokens per second
(other agents' jobs shared the machine; rustmlx prefill as GPU time, wall in parentheses):

| decode rustmlx / llama.cpp | prefill 512 | prefill 2048 |
|---|---|---|
| 98 - 102 / 102 | 1 400 - 1 480 (1 030 - 1 320) / 1 675 | 1 580 - 1 640 (1 380 - 1 430) / 1 660 |

A multi-token call is evaluated block by block (about halving the peak memory of a lazy whole-graph call, 4 - 6 % slower prefill); the loaded weights come to 24.25 GiB for the 22.9 GiB file (page-rounded buffers and derived conv taps).

Chat (`serve`, greedy, thinking on / off, a system message, tools `auto` / `required` / named, a tool result in history):
the same message on both servers in 9 of 11 cases, streamed == non-streamed. The two differences are on purpose: `required` and a named
`tool_choice` hold the reply to a call (the reference answers in prose or calls every tool). Prompts re-sent to the server reuse the
Mamba2 state at the stored anchor positions (`reused_kv` 430 of 431 tokens on a repeat).

### gpt-oss 20B / 120B (MXFP4 GGUF, llama.cpp master of 2026-12-19)

`ggml-org/gpt-oss-{20b,120b}-GGUF` (`gpt-oss-*-MXFP4.gguf`, SHA-256 `27cd6c43...5901` / `582bd40f...c622`),
the README text corpus (60 KB), `-c 512 --chunks 12` (3 060 scored tokens), base file written by
`llama-perplexity`, both engines on the same Metal GPU. Fast is the default tier, Exact is `--exact`.

| model | llama.cpp PPL | rustmlx Fast PPL | rustmlx Exact PPL | mean KLD Fast / Exact | same top p Fast / Exact |
|---|---|---|---|---|---|
| gpt-oss-20b | 11.1066 +/- 0.619 | 11.1244 | 11.1216 | 0.000682 / 0.000698 | 99.31 % / 99.28 % |
| gpt-oss-120b | 10.0223 +/- 0.554 | 10.0242 | 10.0252 | 0.00210 / 0.00266 | 98.20 % / 97.81 % |

The PPL ratio is within 0.35 % (20B) and 0.03 % (120B), well inside the +/- 0.6 uncertainty, with no
NaN or overflow in either run. The 120B's larger KLD tail (max 0.09 Fast, 0.35 Exact) is probably tokens where
the top-4-of-128 expert choice is a near tie (not isolated). The clamped SwiGLU (`min(g, 7)`, `clamp(u, +-7)`) bounds the expert
activation at 56, so the half-precision overflow Mistral Small 4 showed (SwiGLU outputs above 65 504)
cannot occur here. Peak memory of the 120B run: 60 GB (`eval-ppl`), 68 GB footprint.

Speed on the same machine while other jobs held short GPU slots (`bench-decode 64 steps, context 128`;
`bench-prefill 512,2048` with one repetition; llama.cpp `llama-bench -r 3`), tokens per second. rustmlx prefill
is given as GPU time (wall time, which for one cold repetition includes paging the memory-mapped weights in, in parentheses):

| model | decode rustmlx / llama.cpp | prefill 512 rustmlx / llama.cpp | prefill 2048 rustmlx / llama.cpp |
|---|---|---|---|
| gpt-oss-20b (measured under load; see QUANT_MATRIX.md for the quiet-machine figures) | 80 / 120 | 1 690 (1 440) / 1 936 | 1 900 (1 640) / 1 991 |
| gpt-oss-120b | 69 / 99 | 970 (259) / 1 189 | 1 190 (570) / 1 158 |

Chat requests (greedy, `reasoning_effort` low / high, a system message, tools `auto` / `required` / named,
a tool result in history) give the same message (finish reason, content, reasoning, calls) on both servers in 6 of 8 cases on the 20B and 5 of 8 on the 120B; streamed and
non-streamed replies agree in all 16. The differences: the reference ignores a named `tool_choice` and rustmlx holds the
call to the named tool (both models); a near-tie word choice flips (`Hello` vs `Hello.`, `Hi` vs `Hello!`, both models); on the 120B
one reply came without the short `analysis` message the reference wrote (same answer text).

### Kimi-Linear 48B-A3B (`kimi-linear`, Q4_0 GGUF, llama.cpp master of 2026-12-19)

`bartowski/moonshotai_Kimi-Linear-48B-A3B-Instruct-GGUF` (`...-Instruct-Q4_0.gguf`, 28 441 221 792 bytes, SHA-256
`6da0a60d...fe28`), the same 60 KB corpus, `-c 512 --chunks 12` (3 060 scored tokens), base file written by `llama-perplexity`.

| llama.cpp PPL | rustmlx Fast PPL | rustmlx Exact PPL | mean KLD Fast / Exact | same top p Fast / Exact | RMS dp Fast / Exact |
|---|---|---|---|---|---|
| 11.7813 +/- 0.648 | 11.7846 | 11.8016 | 0.00185 / 0.00193 | 98.01 % / 98.11 % | 1.01 % / 1.00 % |

The PPL ratio is within 0.03 % (Fast) and 0.17 % (Exact). A tiny random model of the same layout agrees with a
float64 PyTorch reference of the Hugging Face code to 3e-5 in the logits (docs/FP_CONTRACT_KIMI_LINEAR.md section 3).
The GGUF tokenizer (`kimi-k2` pre-tokenizer: Han runs, camelCase-aware letters, digit triples) gives the ids
llama.cpp gives for 56 texts (accents, scripts, CJK, special tokens, whitespace); the chat template renders as Python jinja2.

Chat through `serve` against `llama-server --jinja` (greedy, plain and streamed): the plain, system and multi-turn
answers are token-identical; a long poem and a tool-result answer diverge after a few tokens (ties between
near-equal logits); `auto` tool calls give the same content and call. `required` and a named `tool_choice` are
grammar-forced from the first token here (a call is always returned: `get_time`), llama-server lets prose precede
them (and, with `required`, answered with prose), the documented difference. Kimi-Linear has no thinking mode.

Speed, same machine with other jobs holding short GPU slots (`bench-decode 64 steps, context 128` three times;
`bench-prefill 512,2048` three times, GPU time; llama.cpp `llama-bench -r 3`), tokens per second: decode 97.7
(97.4 to 99.7) against 124.4; prefill 512: 1 358 (wall 1 075 to 1 195; one run under load 550) against 1 723;
prefill 2048: 1 426 against 1 663. Peak memory of `eval-ppl`: 27 GB resident, 30 GB footprint. So decode runs at
0.79 of llama.cpp and prefill at 0.79 to 0.86; the prefill's KDA recurrence is token-sequential.

## What each engine computes in

**llama.cpp, Metal, prompt batches** (`ggml-metal` at the same commit). Every weight matmul in a
512-token batch takes the `kernel_mul_mm_<type>_f32` path (`mul_mv` is only used for ≤ 8 rows). Its
default instantiation, `kernel_mul_mm<half, half, …>`, stages **both operands in half**: the
dequantised weight tile (exact for F16; rounded for k-quants, whose `d·scale·q − dmin·min` is
computed in f32 first) and the f32 activations. It multiplies them as `simdgroup` 8×8 matrices,
accumulating in f32. Variants with f32 or bf16 operands exist, selected only by a per-op precision
request (`ggml_prec_get_src`), which these models do not make (M3 has no tensor API; the log says so).
Attention is flash attention (auto) over an **f16 KV cache**. An F32 file therefore gives exactly
what an F16 file gives (byte-identical base files here). `-fa off` changes the PPL (995.0171);
`-b 512` does not.

So on Metal there is **no int8 activation quantisation**: that is the CPU backend's `q8_1`/`q8_K`
path. The rounding llama.cpp's GPU path adds is to half precision: of activations, of K/V, and of
dequantised k-quant weights (which would explain why Q4_K files differ most between the engines).

**rustmlx** dequantises GGUF weights exactly as llama.cpp does, bit for bit, and computes in the
model's activation dtype: **f32 for quantised files and F32 files**, with fixed-order f32 FMA chains
(docs/FP_CONTRACT.md). An **F16 file runs entirely in f16 activations**: the loader gives
activations the embedding's dtype, as MLX runs an f16 model in f16, and rounds the F32 norm weights to
f16. Its logits lie on a coarse grid (1/128 at magnitude 16), and it is the one configuration that is
further from the F32 output than llama.cpp's (KLD 0.000057 against 0.000008).

## Conclusions

- **Method:** `eval_ppl` reproduces llama-perplexity's chunking, scored positions, per-token
  arithmetic, statistics and base-file format. Given the same logits it gives the same numbers (to
  5·10⁻⁶ in KLD above, where the two engines' F32 logits are the only difference). Each tool reads
  the other's files.
- **PPL:** on the same F16/F32 weights the engines agree to 4 significant digits (995.16 / 995.26).
- **Hypothesis** (on identical quantised weights rustmlx is closer to the full-precision base,
  because it keeps activations in f32): **supported for Q8_0, Q4_K_M and Q3_K_M** by margins far
  outside the paired noise. Q8_0: mean KLD 0.000003 against 0.000008 vs the F32 base, rustmlx closer
  on 76 % of tokens. Q4_K_M and Q3_K_M: 0.0021 and 0.0026 lower KLD (≈ 6 paired standard errors) and
  lower PPL (1107.7 against 1113.4; 859.8 against 866.9). For Q4_K_M llama.cpp's own tool confirms it.
  **Not significant for Q6_K** (0.000035 ± 0.000019). **Reversed for Q2_K** (llama.cpp lower by
  0.0013 ± 0.0002 on a KLD of 5.2; at that error level the engines' rounding differences are not
  systematically towards or away from the base). **Reversed for F16** by design: rustmlx runs an F16
  file in f16 activations.
- Top-1 agreement and RMS Δp follow KLD but are coarser: the top-1 differences are within about one
  binomial standard error (0.05-0.7 %).
- The effect is **small next to quantisation itself**: at most 0.6 % of the quantisation KLD
  (Q4_K_M: 0.0021 of 0.41). The engine does not change how quantisation types rank.

## Open issues

- **Model:** an embedding fine-tune with Q8_0-derived weights is a weak stand-in: absolute PPL is
  meaningless and quantisation KLDs are ~10× a chat model's. Re-run on a small chat model with its
  original F16/BF16 weights (e.g. Qwen3-0.6B or Llama-3.2-1B), on more chunks and a longer context.
- **rustmlx runs F16 files in f16 by default:** right for MLX parity, but it makes F16 the one file
  type where rustmlx is less accurate than llama.cpp. **Partly addressed** by the opt-in
  `--f32-residual` (`GgufLoadOptions { f32_residual: true }`,
  [FP_CONTRACT_GGUF_F32_RESIDUAL.md](FP_CONTRACT_GGUF_F32_RESIDUAL.md)): the residual stream, norms,
  RoPE, SwiGLU and attention run in f32 and every matmul accumulates into an f32 result, but each
  matmul's activation operand is still rounded to the weights' 16-bit dtype first (llama.cpp Metal's
  precision, not the f32 operands quantised files get). It is inference-only, and the table above
  has not been re-measured with it.
- **Not implemented:** `--ppl-stride` (strided perplexity, `perplexity_v2`), HellaSwag,
  Winogrande, multiple choice. Only `-c 512` was measured.
- **llama's base format is lossy:** 16-nat window, u16 codes (KLD floor ~10⁻⁵, of either sign),
  PPL(base) biased low for heavy-tailed models, and a coded file used as the model side
  (`--logits`) has lost the tail below the window (`decode_row_as_logits` drops it; KLD then reads
  ~3·10⁻⁴ low). Use the `RXLOGIT1` format whenever both sides can be rustmlx.
- **Corpus size:** 20 chunks (5 100 tokens) keep base files at 1.5 GB (llama) / 3.1 GB (ours); the
  full test set (584 chunks) would need 45 / 90 GB.

## Structured extraction vs llama.cpp: AMD 2015-04-16 8-K (~10.9k tokens)

Moved from the README. A single document, two engines, greedy and `temperature = 0.3`.

### Byte-identical prefix & warm-cache determinism
At `temperature = 0.0` (greedy), `llama.cpp` and `rustmlx` produced the **exact same first 199 characters**, agreeing on all 6 closed categorical labels (`6/6` match with `agy-cli`) and identical JSON key order up to `"highlight_count":`, before diverging only on extraction verbosity:

| Engine | After char 200 | Tokens | Chars |
|---|---|---:|---:|
| `llama.cpp` | `3,"highlights":[...]` | 918 | 3,641 |
| `rustmlx` | `5,"highlights":[...]` | 1,741 | 6,283 |

`rustmlx` also verified bit-for-bit internal determinism under non-zero temperature: a warm `temp = 0.3` run importing `10,899` Radix-cached tokens (`48 ms` TTFT) produced **100% byte-identical** output to the earlier cold run.

### Head-to-head scorecard

| Metric | `agy-cli` | `llama.cpp` (`0.0` / `0.3`) | `rustmlx` (`0.0` / `0.3`) | Notes |
|---|---|---|---|---|
| Prompt tokens | — | 10,913 | 10,900 | `llama.cpp` adds ~13-tok header |
| Cold prefill (~10.9k) | — | 1,238 tok/s (`8.81 s`) | 381 tok/s (`28.6 s`) | `llama.cpp` 3.25× faster |
| Warm TTFT | — | `0.038 s` | `0.048 s` | Both `< 50 ms` |
| Greedy decode (`temp=0.0`) | — | 121 tok/s (`918` out) | 57 tok/s (`1,741` out) | `llama.cpp` 2.14× faster |
| Prod decode (`temp=0.3`) | — | 120 tok/s (`1,060` out) | 41 tok/s (`1,612–1,795` out) | `llama.cpp` 2.9× faster |
| 6 closed ML labels | 6/6 | 6/6 ✅ | 6/6 ✅ | Identical |
| `highlights` / `lowlights` (net) | 3 / 4 | 3 / 4 ✅ | 5 / 4 ⚠ | `llama.cpp` matched `agy-cli` |
| `n_quant_signals` (max 8) | 8 | 0 (omitted) ❌ | 8 ✅ | `llama.cpp` dropped the array |
| `json_object` schema (pass-1) | ok | ok ✅ | `string_too_long` (`346 > 320`) | `rustmlx` ~25 chars over |
| Factual hallucinations | 0 | 0 | 0 | Both fully grounded |
| Covenant / GF spend recall | High | Good | Deepest | `rustmlx` extracted ~75% more detail |

- **Correctness**: Both engines are fully grounded (`0` hallucinations) and match `6/6` on the closed categorical labels.
- **Completeness**: `rustmlx` populated more structured fields (including all 8 `quant_signals`) and extracted deeper covenant detail; `llama.cpp` was more concise and matched the baseline highlight count.
- **Speed**: `llama.cpp` remains faster on raw prefill and decode for this workload, while both engines achieve `< 50 ms` warm TTFT.

### Nanbeige4.3-3B (`nanbeige`, Q4_K_M GGUF, llama.cpp master of 2026-12-19)

`Nanbeige/Nanbeige4.3-3B-GGUF` (`Nanbeige4.3-3B-Q4_K_M.gguf`, 2 793 675 360 bytes: 22 blocks run twice, 44 KV slots),
the same 60 KB corpus, `-c 512 --chunks 12` (3 060 scored tokens), base file written by `llama-perplexity`.

| llama.cpp PPL | rustmlx Fast PPL | rustmlx Exact PPL | mean KLD Fast / Exact | same top p Fast / Exact | RMS dp Fast / Exact |
|---|---|---|---|---|---|
| 15.0593 +/- 0.951 | 15.0440 | 15.0452 | 0.00047 / 0.00048 | 99.28 % / 99.31 % | 0.58 % / 0.59 % |

The PPL ratio is within 0.1 % in both modes. A tiny random model of the same layout agrees with a float64
PyTorch reference of the Hugging Face code to 3e-6 in the logits (docs/FP_CONTRACT_NANBEIGE.md section 3). The
GGUF tokenizer (SentencePiece, `metaspace.prepend_scheme = first`) gives the ids llama.cpp gives for 40 texts in
three parse modes; the chat template renders as Python jinja2.

`serve` smoke test (greedy): a chat answer with the thought in `reasoning_content`, an XML tool call
(`get_weather`, `finish_reason: tool_calls`, plain and streamed) and the answer to a tool result.

Speed, other jobs still on the machine (load 2 to 4; `bench-decode 64 steps, context 128` three times, `bench-prefill`
512 and 2048 three times, `llama-bench -r 3`), tokens per second: decode 70 to 81 against 22.4 (llama.cpp's run was
noisy); prefill 512: 297 (best 367) against 516 +/- 194; prefill 2048: 779 against 444 +/- 28. Indicative only, not
an idle-machine measurement.

### MiniCPM5-15B-A2.5B (`minicpm5_moe`, Q4_K_M GGUF, llama.cpp master of 2026-12-19)

`openbmb/MiniCPM5-15B-A2.5B-GGUF` (`MiniCPM5-15B-A2.5B-Q4_K_M.gguf`, 9 115 883 936 bytes), the same 60 KB corpus,
`-c 512 --chunks 12` (3 060 scored tokens), base file written by `llama-perplexity`.

| llama.cpp PPL | rustmlx Fast PPL | rustmlx Exact PPL | mean KLD Fast / Exact | same top p Fast / Exact | RMS dp Fast / Exact |
|---|---|---|---|---|---|
| 8.6486 +/- 0.451 | 8.6604 | 8.6403 | 0.00366 / 0.00378 | 97.19 % / 97.45 % | 1.40 % / 1.47 % |

The PPL ratio is within 0.15 %. The KLD is larger than on a dense model: 16 of 160 experts are chosen per token, and a
near-tie in the router flips the chosen set between engines. A tiny random model of the same layout agrees with
transformers' float64 reference to 3e-6 (docs/FP_CONTRACT_MINICPM5.md section 4). The `minicpm5` pre-tokenizer gives
llama.cpp's ids for 46 texts in three parse modes; the chat template renders as Python jinja2.

`serve` smoke test (greedy): the thought in `reasoning_content`, an `auto` tool call (plain and streamed), a forced
(`required`) call and the answer to a tool result.

Speed, same conditions: decode 153 tokens/s (6.5 ms per step, three runs within 1.5 %) against 54 +/- 48 (noisy run);
prefill 512: 568 (best 945) against 1448 +/- 564; prefill 2048: 704 against 743 +/- 8. Indicative only.

### LFM2-8B-A1B (`lfm2moe`, Q4_K_M GGUF, llama.cpp master of 2026-12-20)

`LiquidAI/LFM2-8B-A1B-GGUF` (`LFM2-8B-A1B-Q4_K_M.gguf`, 5 044 779 712 bytes), the same 60 KB corpus, `-c 512 --chunks 12`
(3 060 scored tokens), base file written by `llama-perplexity` on the GPU.

| llama.cpp PPL | rustmlx Fast PPL | rustmlx Exact PPL | mean KLD Fast / Exact | same top p Fast / Exact | RMS dp Fast / Exact |
|---|---|---|---|---|---|
| 23.4366 +/- 1.611 | 23.4578 | 23.3719 | 0.01615 / 0.01566 | 95.29 % / 95.33 % | 3.06 % / 2.96 % |

PPL ratio 1.0009 / 0.9995. The KLD is high for a 4-bit file, and it is the model, not the engine: `llama-perplexity` on
the CPU backend (`-ngl 0`) against its own GPU base gives mean KLD 0.0464, same top p 91.24 %, RMS dp 4.91 %, three times
rustmlx's distance. With 4 of 32 sigmoid-routed experts per token, near-ties in the router flip the chosen set between any
two arithmetics. A tiny random model of the same layout agrees with an independent f64 oracle to 5e-4 in the logits
(docs/FP_CONTRACT_LFM2.md section 3); GPU == CPU bit for bit.

Speed (`bench-decode 64 128` three times, `bench-prefill 512,2048 1`, `llama-bench -r 3`, other jobs on the machine at load
4 to 10), tokens per second:

| decode rustmlx / llama.cpp | prefill 512 | prefill 2048 |
|---|---|---|
| 196 - 208 / 261 +/- 3 | 3 408 (GPU time 3 800) / 4 344 +/- 5 | 4 290 (GPU time 4 440) / 4 289 +/- 0.4 |

Decode is 0.75 to 0.80 of the reference (441 dispatches and 357 barriers per step, no LFM2-specific fusion yet); the first run
after a reboot reads the 5 GB file from disk (about 25 s to the first decode, then the figures above). Prefill is on par at 2048.
Weights resident 4.71 GiB.

`serve` smoke test (greedy, real file): a chat answer, a follow-up turn that reuses the stored conv state at the anchor
(27 of 42 prompt tokens cached), and a `tools` request, which returns the model's Pythonic call as plain content (no tool
family yet).
