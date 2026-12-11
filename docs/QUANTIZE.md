# GGUF quantiser: research notes and measurements

rustmlx can write GGUF Q8_0, Q5_0, Q4_K, Q5_K and Q6_K files, and the Q4_K_M mix, from dense
F32/F16/BF16 weights in a GGUF file or a Hugging Face safetensors directory, with or without an
importance matrix (usage: [quantize-guide.md](quantize-guide.md)):

```
cargo run --release -p rustmlx --example quantize -- --type q8_0|q6_k|q4_k_m|q4_k|q4_k_pure|f16|bf16|f32 \
  --input <model.gguf|hf-dir> --output <out.gguf> [--imatrix <imatrix.gguf|.dat>] [--name NAME] [--pre llama-bpe|qwen2] [--threads N]
```

- `reference::gguf_quant`: the per-row encoder, pinned in FP_CONTRACT.md, "GGUF quantisation (encoder)".
- `rustmlx::gguf_quantize`: the tensor-type rules and the file driver.
- `rustmlx::gguf_write`: the GGUF writer.
- `rustmlx::imatrix`: imatrix files (GGUF and legacy `.dat`), read as `llama-quantize` reads them.
- `rustmlx::hf_to_gguf`: safetensors directory to GGUF, as `convert_hf_to_gguf.py` writes it.

This document records how llama.cpp quantises, what has to match for the bytes to agree, and how
closely we match it.

**Result.** On Qwen3-Embedding-0.6B, our Q8_0, Q6_K and Q4_K_M files are **byte-identical to
`llama-quantize`'s**, whole file included (metadata, tensor directory and data), **with and without
an imatrix** (GGUF or legacy `.dat`). The input was the model's F16 copy, and Homebrew llama.cpp
built it. A Hugging Face directory of the same weights converts to a GGUF byte-identical to
`convert_hf_to_gguf.py`'s (F16, BF16 and F32), and directory to Q4_K_M with an imatrix is
byte-identical to `convert_hf_to_gguf.py` followed by `llama-quantize --imatrix`. Synthetic 80-layer
models reproduce llama.cpp's 70B rule (attn_v to Q5_K) and its Q4_K → Q5_0 fallback byte for byte.

## Sources

| What | Where |
|---|---|
| llama.cpp source read | `ggml/src/ggml-quants.c`, `ggml/src/ggml.c`, `ggml/src/ggml-impl.h`, `src/llama-quant.cpp` and `src/llama-model-loader.h` at commit **1579b02** (2026-12-04, "bump version to 1.1.1"). That is the commit of the installed Homebrew build: `llama-cli --version` prints `1.1.1 (build 12977, commit 1579b0254)`. |
| Other checkouts | The quantiser functions are textually identical at **312cf03** and **3a4d304**. This was checked function by function. |
| Binary measured | Homebrew `llama.cpp` 1.1.1, linked against Homebrew `ggml` 1.2.0 (`libggml-base.1.2.0.dylib`, poured bottle). It was built with AppleClang 21.0.0 for arm64. |
| Line numbers below | `ggml-quants.c` at 1579b02. At 312cf03 the same functions sit 74 to 127 lines earlier (`quantize_row_q8_0_ref` 199, `make_qkx2_quants` 682, `quantize_row_q4_K_ref` 1340, `quantize_row_q6_K_ref` 1752). |

The relevant functions in `ggml-quants.c` (1579b02):

| Function | Line |
|---|---|
| `GROUP_MAX_EPS` | 20 |
| `quantize_row_q8_0_ref` | 273 |
| `nearest_int` | 630 |
| `make_qx_quants` | 637 |
| `make_qkx2_quants` | 808 |
| `get_scale_min_k4` | 889 |
| `make_qkx3_quants` | 1002 |
| `make_qp_quants` | 1086 |
| `quantize_row_q4_K_ref` | 1467 |
| `quantize_row_q4_K_impl` | 1563 |
| `quantize_q4_K` | 1636 |
| `quantize_row_q6_K_ref` | 1879 |
| `quantize_row_q6_K_impl` | 1980 |
| `quantize_q6_K` | 2064 |
| `quantize_q8_0` | 2305 |

The dispatch is `ggml_quantize_chunk` in `ggml.c` (8322).

## Which path `llama-quantize` takes

`llama-quantize` calls `ggml_quantize_chunk(new_type, ..., imatrix)` per chunk of rows
(`llama-quant.cpp` 852/884). Without `--imatrix` the imatrix pointer is NULL, and then:

- `quantize_q8_0` ignores `quant_weights` and always calls `quantize_row_q8_0_ref`.
- `quantize_q4_K` and `quantize_q6_K` call `quantize_row_q4_K_ref` and `quantize_row_q6_K_ref` when
  `quant_weights == NULL`. They call the weighted `_impl` versions only with an imatrix.

So **without an imatrix, the `_ref` functions are the whole story**. With one, Q4_K, Q5_K, Q6_K
and Q5_0 take the weighted `_impl` paths (section "imatrix" below); Q8_0 still ignores it.

## The algorithms

`nearest_int(v)` (630) adds 1.5·2²³ in f32 and reads the low 23 mantissa bits minus 2²². For
`|v| ≤ 2²² − 1` that is round half to even. The assert that guards the range is compiled out in
release builds. Our `nearest_int` computes the same bits.

### Q8_0 (273)

For each block of 32 values:

1. `amax = MAX(amax, fabsf(x))` from 0. The macro is `a > b ? a : b`, so a NaN in the block is
   replaced by the next element unless the NaN comes last.
2. `d = amax/127` and `id = d ? 1/d : 0`.
3. The stored scale is `fp16(d)`.
4. Each quant is `roundf(x·id)`, round half away from zero, converted to int8.

The quants use the f32 `d`, not the f16-rounded one. There is no search.

### Q4_K (1467)

For each super-block of 256 values (8 sub-blocks of 32):

1. **Weights.** For each sub-block, `sum_x2 = Σ x²` and `av_x = sqrt(sum_x2/32)`. Each value's
   weight is `w = av_x + |x|`.
2. **Sub-block scale and min.** `make_qkx2_quants(32, nmax = 15, x, w, rmin = −1, rdelta = 0.1,
   nstep = 20, use_mad = false)` (808):
   1. Find the sub-block's min and max, clamp the min to ≤ 0, and accumulate `sum_w` and
      `sum_x = Σ w·x`.
   2. If max == min, all quants are 0 and the function returns scale 0 and `the_min = −min`.
   3. The start point is `iscale = 15/(max − min)`, with error `Σ w·(scale·L + min − x)²`.
   4. **Search.** It tries 21 candidates `iscale = (−1 + 0.1·is + 15)/(max − min)` for
      `is = 0..=20`. For each, it rounds the quants, then solves the weighted least-squares fit of
      `x ≈ scale·L + min`:
      - `D = Σw·Σwl² − (Σwl)²`, `scale = (Σw·Σwlx − Σwx·Σwl)/D` and `min = (Σwl²·Σwx − Σwl·Σwlx)/D`.
      - If `min > 0`, it sets min to 0 and `scale = Σwlx/Σwl²`.
      - It keeps the candidate when its error is strictly smaller.
   5. **Subtle point.** An accepted candidate replaces `min`, and later candidates use the new
      `min`, both in `x − min` and in `max − min`. The function returns `(scale, −min)`.
3. **6-bit codes.** Let `max_scale` and `max_min` be the largest sub-block scale and min.
   - The codes are `ls = MIN(63, (uint8)nearest_int(63/max_scale · scale_j))`, and likewise `lm`
     for the mins.
   - `d = fp16(max_scale/63)` and `dmin = fp16(max_min/63)`.
   - The codes are packed as `get_scale_min_k4` (889) unpacks them:
     - For j < 4, the low 6 bits of bytes j and j+4.
     - For j ≥ 4, the low nibbles of byte j+4, with the top 2 bits in bits 6–7 of bytes j−4 and j.
4. **Final quants.** The quants are recomputed against the *stored* f16 scales:
   `L = clamp(nearest_int((x + fp16(dmin)·m)/(fp16(d)·sc)), 0, 15)`. A sub-block whose `fp16(d)·sc`
   is 0 **keeps make_qkx2's L**, because L is not reset.

### Q6_K (1879)

For each super-block of 256 values (16 sub-blocks of 16):

1. **Sub-block scale.** `make_qx_quants(16, nmax = 32, x, rmse_type = 1, qw = NULL)` (637), with
   weights `w = x²`:
   1. `max` is the signed value of largest |x|, the first one on ties.
   2. If `amax < 1e-15` (`GROUP_MAX_EPS`), all quants are 0 and the scale is 0.
   3. Start from `iscale = −32/max` and `l = clamp(nearest_int(iscale·x), −32, 31)`, giving
      `scale = Σwxl/Σwl²` and `best = scale·Σwxl`.
   4. **Search.** It tries 18 candidates `iscale = −(32 + 0.1·is)/max` for `is = −9..=9`, skipping
      0. It accepts one when `Σwl² > 0` and `(Σwxl)² > best·Σwl²` (strict).
2. **Block scale.** `max_scale` is the sub-block scale of largest magnitude. If that magnitude is
   below `GROUP_MAX_EPS`, the block is all zero bytes.
3. **Int8 scales.** `iscale = −128/max_scale`, `d = fp16(1/iscale)` and
   `scales[ib] = MIN(127, nearest_int(iscale·scale_ib))` as int8. The result is ≥ −128, because
   |scale_ib| ≤ |max_scale|.
4. **Final quants.** `L = clamp(nearest_int(x/(fp16(d)·sc)), −32, 31) + 32`. A sub-block whose
   `fp16(d)·sc` is 0 keeps make_qx's L.

### Ties, NaN, inf and subnormals

- **Ties.** `nearest_int` rounds half to even. Q8_0's `roundf` rounds half away from zero. Every
  search keeps the earlier candidate on equal error (strict `<` or `>`). On equal |x|, the first
  value is the max.
- **NaN and inf.** llama.cpp has no policy for them. NaN poisons the sums, and `(int8)NaN` is
  undefined behaviour. `llama-quantize` then rejects its own output in `ggml_validate_row_data`
  (`llama-quant.cpp` 853). **We pin non-finite input as an error.** A finite input whose f16 scale
  would overflow, e.g. a Q8_0 block with amax > 65504·127, is also an error, as is a sub-block
  search that overflows to NaN.
- **Subnormals.** llama.cpp runs on the CPU with IEEE subnormals (macOS arm64 leaves `FPCR.FZ` off).
  `reference::ops` flushes them (DAZ/FTZ), so a subnormal input reads as ±0.

## Determinism: the fma question

llama.cpp's quantiser is plain C float code, so its bits depend on the compiler. The question is
whether `a*b + c` is contracted into an fma. ggml's CMake sets no `-ffp-contract`, so AppleClang
applies its C default, **`-ffp-contract=on`**: contraction is allowed *within one expression*,
never across statements or across inlined calls such as `nearest_int`. Whether a contractible
expression is actually fused is then the optimiser's choice: clang emits `llvm.fmuladd`, which may
become one `fmadd` or a separate `fmul` and `fadd`. The only reliable answer is the machine code.

The functions were read in the Homebrew `libggml-base.1.2.0.dylib` (`otool -tV`). The counts are of
`fmadd`/`fmsub`/`fnmadd`/`fmla` instructions:

| Function | fma | Fused sites | Not fused |
|---|---|---|---|
| `quantize_row_q8_0_ref` | 0 | — | — |
| `quantize_row_q4_K_ref` | 0 | — | `sum_x2 += x*x`: the loop is vectorised as `fmul.4s` then 4 ordered `fadd`s, so the product is rounded and the sum keeps index order. `fabsf` is used for the weights. |
| `make_qkx2_quants` | 12 | `sum_x += w*x`; `diff = scale*L + min - x` (fused `scale*L + min`); `best += w*diff²` (fused `w*diff2 + best`, with `diff*diff` a separate `fmul`); `rmin + rdelta*is` (fused; then `+ nmax` is a separate add); `sum_l += w*l`; `sum_l2 += (w*l)*l` (`w*l` rounded first); `sum_xl += (w*l)*x`; `D = fma(sum_w, sum_l2, -(sum_l*sum_l))`; `this_scale = fma(sum_w, sum_xl, sum_x*(-sum_l))/D`; `this_min = fma(sum_l2, sum_x, -(sum_xl*sum_l))/D` | `sum_w += w`; `sum_x` starts from `w0*x0` (`fmul`) |
| `make_qx_quants` | 5 | `sumlx += (w*x)*l`, `suml2 += (w*l)*l` (inner product rounded); candidate `-(nmax + 0.1*is)` is one `fnmadd` | `w = x*x`; `best = sumlx*scale`; the acceptance test `sumlx² > best·suml2` is two `fmul`s |
| `quantize_row_q6_K_ref` | 0 | — | — |

The conversion `GGML_FP32_TO_FP16` is ggml's software routine (`ggml-impl.h` 462). It is not a
hardware `fcvt`. An exhaustive check over all finite f32 found it equal to hardware RNE, i.e.
`fp::f32_to_f16` (`scripts/ggml_quant_harness.c fp16`: 0 mismatches).

**What exact reproduction needs.** Each fused site is written `ops::fma`, and each unfused one
`ops::mul` then `ops::add`, in source order. The pinned definitions in FP_CONTRACT.md spell out
every site. `x/32` versus `x·2⁻⁵` is the same in IEEE, so it needs no choice. We measured how much
this matters by unfusing one site at a time (the mutants below): each of `sum_x`, `D`, `diff` and
Q6_K's `sumlx` changes 0.3–1% of super-blocks, and fusing the unfused `sum_x2` changes 0.2%.

Two fused sites are **provably invisible**, Q4_K's `rmin + rdelta·is` and Q6_K's `nmax + 0.1·is`.
The fused and unfused results differ only for Q4_K's `is` = 7 and 9, and adding 15 rounds both to
the same f32 (test `candidate_grids_do_not_depend_on_fusion`).

**What stays uncertain.**

1. **Another llama.cpp build can quantise differently.** That includes another compiler, another
   clang version whose vectoriser splits or keeps different `fmuladd`s, `-ffp-contract=off/fast`,
   or a non-Apple target. Our encoder does not change; our agreement with that build is then
   unmeasured. `scripts/ggml_quant_harness.c` plus the ignored test
   `reference/tests/gguf_quant_llama.rs` re-measure it in seconds against any installed
   `libggml-base`.
2. **Subnormal intermediates.** llama.cpp keeps them and we flush them. They arise only for tiny
   nonzero weights, e.g. Q6_K's `w·x·l = x³·l` for |x| < 2⁻⁴². F16-sourced inputs (smallest nonzero
   2⁻²⁴) never reach that range, but BF16/F32 inputs with such weights could quantise differently.
   A subnormal *input* reads as 0 in our encoder. llama.cpp would also give it a quant of 0, but it
   can still influence llama.cpp's scale search.

## `llama-quantize`'s type rules (Q4_K_M) and what we implement

These are from `llama_tensor_get_type_impl` (`llama-quant.cpp` 517) and its callers.

**Implemented**, for the `llama`, `qwen2` and `qwen3` dense architectures:

- **What is quantised** (`tensor_allows_quantization`, 288): tensors with `ggml_n_dims ≥ 2`, a name
  ending in `weight`, and no `_norm.weight`, `ffn_gate_inp.weight` or similar in it. Others are
  copied in their input type. A `[K, 1]` tensor counts as 1-D.
- **Output embedding** (578): `output.weight`, or `token_embd.weight` when the file has no
  `output.weight` (tied), becomes Q6_K. If the row length is not a multiple of 256 it becomes Q8_0
  instead. This rule applies to every non-pure ftype, but only changes the type for Q4_K_M among
  ours.
- **`attn_v`** (and `attn_qkv`, `attn_kv_b`; 659): Q6_K when `use_more_bits(i, n)`, where i counts
  attn_v tensors and n is their total.
  `use_more_bits(i, n) = i < n/8 || i ≥ 7n/8 || (i − n/8) % 3 == 2` (522).
- **`ffn_down`** (700): Q6_K when `use_more_bits(i_ffn_down, n_layer)`, with
  `n_layer = {arch}.block_count`.
- **Everything else** that is quantised becomes Q4_K.
- **70B** (662-667): for `LLM_TYPE_70B`, an attn_v that would be Q4_K (or Q3_K) becomes **Q5_K**;
  use_more_bits layers stay Q6_K. `LLM_TYPE_70B` is set by the model loader
  (`src/models/llama.cpp` 28: llama with 80 layers and `n_head != n_head_kv`, else 65B;
  `src/models/qwen2.cpp` 14: qwen2 with 80 layers; qwen3 has no 70B type).
- **Order.** llama-quantize visits tensors in `weights_map` order, sorted by layer number (`blk.N.`,
  -1 otherwise) and then name (`llama-model-loader.h` 52 `weight_name_comparer`), and **writes them
  in that order**. The counters follow it, and so does our output (`gguf_quantize::llama_order`),
  whatever the input's order. (Before the safetensors path we kept the input order; inputs from
  `convert_hf_to_gguf.py`, sorted by Hugging Face name so `layers.10` comes before `layers.2`,
  showed the difference.)
- **Row-length fallbacks** (`tensor_type_fallback`, 487, `fallback_type_for` 461; applied even with
  `--pure`):
  - Q6_K becomes Q8_0, Q4_K becomes **Q5_0**, Q5_K becomes Q5_1 (not implemented: refused).
  - A type with no 32-block fallback (Q8_0), or a row not divisible by 32, becomes F16.
- **Metadata** (3316–3318): every key is copied with its type tag.
  - `general.quantization_version = 2` (u32) and `general.file_type` (u32) are set:
    7 Q8_0, 15 Q4_K_M, 18 Q6_K. `q4_k` is an alias of `q4_k_m` (as in llama-quantize); our `q4_k_pure` (every tensor Q4_K) writes 15, as `--pure ... Q4_K_M` does.
  - The `split.*` keys are not handled; split files are not supported.
- **Required keys.** We refuse an input that lacks `general.architecture`, `{arch}.block_count`,
  `.context_length`, `.embedding_length`, `.attention.head_count` or `tokenizer.ggml.model`.

- **imatrix**: see "imatrix" below. Its metadata keys follow `general.file_type`.

**Refused or out of scope:**

- **Type mixes other than Q4_K_M**, and Q4_K_M rules for other architectures (falcon, MoE
  `n_expert == 8`, glm5/raon1/muse_spark floors). These are refused for q4_k_m. The pure types work
  for any architecture.
- **Per-expert (3-D) imatrix entries**, and `--include-weights` / `--exclude-weights`.
- **Other llama-quantize options:** `--tensor-type`, `--output-tensor-type`,
  `--token-embedding-type`, `--prune-layers`, `--keep-split`, `--target-bpw`, and requantising
  already-quantised inputs (`--allow-requantize`). A quantised input tensor is an error.
- **Q5_1, Q3_K, Q2_K, Q4_0/1 and IQ encoders** (they can be read, not written), so the Q5_K → Q5_1
  fallback is refused.

## Q5_0 and Q5_K

Needed for the Q4_K → Q5_0 fallback and the 70B attn_v rule. `ggml-quants.c` (1579b02):
`quantize_row_q5_0_ref` 184, `quantize_row_q5_K_ref` 1654, `quantize_row_q5_K_impl` 1768,
`quantize_q5_K` 1861, `quantize_row_q5_0_impl` 2198, `quantize_q5_0` 2237.

- **Q5_0** (ref): the signed value of largest magnitude (first on ties, `amax < |x|`),
  `d = max / -16`, `id = 1/d`, `q = MIN(31, (int8_t)(x·id + 16.5f))`, low nibbles in `qs`, fifth bits
  in a little-endian u32 `qh`. The machine code multiplies by -1/16 (exact), computes `x·id` and
  `+ 16.5` as separate vector ops (no fma: `x0` is its own statement), truncates with `fcvtzs`, keeps
  the low byte and takes a signed byte minimum with 31. A zero block stores `d = -0` and every quant
  16 (not zero bytes).
- **Weighted Q5_0** (`_impl`): `sigma2 = Σx²/n_per_row` over **the whole row** (a scalar `fmadd`
  loop: fused, unlike Q4_K's vectorised `fmul` + `fadd`), weights `qw·sqrt(sigma2 + x²)` (the `+` fused,
  `fmla.4s`), then `make_qx_quants(32, 16, ..., weights)` (the same specialised clone as Q6_K: 5
  fused sites) whose scale is the block's `d`; the quants are not recomputed against `f16(d)`.
- **Q5_K** (ref): Q4_K's algorithm with `make_qkx2_quants(32, 31, ..., rmin -0.5, rdelta 0.1,
  nstep 15)`. `make_qkx2_quants` is one function for both callers; rdelta is constant-propagated
  (both pass 0.1), rmin, nmax and nstep arrive in registers, so the fused sites are Q4_K's. The final
  quants clamp to 31 and the fifth bits go to `qh[32]` (`1 << 2c` and `2 << 2c` for the pair c of
  64-value chunks).
- **Weighted Q5_K** (`_impl`): Q4_K's weighted path with nmax 31 in `make_qkx3_quants`, plus
  `ls = MIN(63, Ls[j])`, `lm = MIN(63, Lm[j])` before packing (absent from Q4_K's `_impl`).

## imatrix

### Files (`tools/imatrix/imatrix.cpp`, `common/imatrix-loader.cpp`)

`llama-imatrix -m model.gguf -f calib.txt -o imatrix.gguf` runs the model over chunks of `-c` tokens
and, for every matrix multiplication whose weight is named `blk.*` (plus `output.weight` /
`token_embd.weight` with `--process-output`; batches under 16 tokens are skipped, collect 560-580),
accumulates per input column c the **sum of squared activations** `Σ x_c²` (in f32, `acc[j] +=
x[j]*x[j]`, 713) and the activation sum `Σ x_c`, and counts the token rows (`counts += nrows`, 743).
MoE (`MUL_MAT_ID`) entries keep one count and one column block per expert.

- **GGUF format** (default; `save_imatrix` 866): keys `general.type = "imatrix"`, `imatrix.datasets`
  (string array), `imatrix.chunk_count`, `imatrix.chunk_size` (u32), `imatrix.stats_schema`; per
  entry (sorted names) tensors `<name>.in_sum2` (F32 `[cols, n_mat]`, Σx²), `<name>.counts`
  (F32 `[1, n_mat]`), `<name>.in_sum` (Σx) and `<name>.stats`. The raw sums are stored, not means.
- **Legacy `.dat`** (`--output-format dat`, `save_imatrix_legacy` 761): i32 entry count; per entry
  i32 name length, name, i32 `ncall = ceil(max count / chunk_size)`, i32 value count, f32 values
  `(Σx²/count)·ncall`; then optionally i32 chunk count and an i32-length-prefixed dataset name.
- **Loader** (`common_imatrix_load`): GGUF if `gguf_init_from_file` succeeds, else legacy. GGUF
  needs `in_sum2` and `counts` (F32) for every name; counts are rounded with `lround`.

### What `llama-quantize --imatrix` passes (`tools/quantize/quantize.cpp` 198-305, 744-785)

`quant_weights` for column c of matrix j is `in_sum2[j][c] / (float)count_j` (1 when the count is
not positive) for GGUF, `values[c] / (float)ncall` (the stored values when ncall is 0) for legacy.
Entries without counts or sums are dropped. The tensor of the same name (`remap_imatrix` only
renames with `--prune-layers`) gets these per-column weights for **every row**
(`llama_tensor_quantize_impl` 841); a missing entry quantises without weights; a size other than
`ne0·ne2·ne3` is an error except for `token_embd` (`llama-quant.cpp` 3662-3682). Non-finite values
are refused (3270). The output gets four keys after `general.file_type`, through kv overrides
(3325-3343): `quantize.imatrix.file` (the file name), `quantize.imatrix.dataset` (the first dataset's
file name, if any), `quantize.imatrix.entries_count` and `quantize.imatrix.chunks_count` (u32, the
latter only if positive). ggml's `gguf_set_val_*` removes a key and appends it, so
`general.quantization_version` and `general.file_type` also move to the end of the input's keys
(our driver used to set them in place, which only agreed when they were already last).

### The weighted encoders (`ggml-quants.c` 1579b02)

- **Q4_K** (`quantize_row_q4_K_impl` 1563, inlined into `quantize_q4_K` 1636):
  `sigma2 = 2·Σx²/256` over the super-block (vectorised `fmul.4s`, then index-ordered `fadd`s;
  `·2` as `x + x` and `/256` as `·2⁻⁸`, both exact), weights `w = qw·sqrt(sigma2 + x²)` (the `+` fused:
  `fmla.4s`), `sw_j = Σ w` per sub-block (ordered). Each sub-block: `make_qkx3_quants(32, 15, x, w,
  rmin -0.9, rdelta 0.05, nstep 36)` (1002), with make_qkx2's fused sites, `max <= min` for the flat
  case, and the search's `v > 0 ? nearest_int(MIN(v, nmax)) : 0`. The 8 scales and 8 mins get their
  6-bit codes from `make_qp_quants(8, 63, v, L, sw)` (1086): the initial `nearest_int(63/max · v)`
  stored as `uint8_t`, a 9-candidate search over `(0.1·is + 63)/max`, the least-squares sums, then up
  to 5 rounds of coordinate refinement; its return value is the super-block `d` (or `dmin`). The final
  quants are the plain path's.
- **Q6_K** (`quantize_row_q6_K_impl` 1980): `make_qx_quants(16, 32, x, L, 1, qw)` with the raw
  imatrix values as weights (no `sqrt(sigma2 + x²)`: that line is commented out in the source);
  otherwise Q6_K's plain path. The same machine code serves both: a clone of `make_qx_quants`
  specialised for rmse_type 1, choosing `w = qw ? qw[i] : x·x` per element.
- **Q8_0** (`quantize_q8_0` 2305): ignores the weights.

**Fused sites** (`otool -tV` on Homebrew `libggml-base.1.2.0.dylib`):

| Function | fma | Fused sites | Not fused |
|---|---|---|---|
| `make_qkx3_quants` | 12 | make_qkx2's twelve: `sum_x`, `diff = scale·L + min`, `best += w·diff²`, `rmin + rdelta·is`, `sum_l`, `sum_l2 += (w·l)·l`, `sum_xl += (w·l)·x`, `D`, `this_scale`, `this_min`, and the candidate error's `diff` and `+=` | `sum_w`; `sum_x` starts from `w0·x0` |
| `make_qp_quants` | 11 | `e = x − scale·L` as `fma(−scale, L, x)` (initial and per candidate, `−scale` computed as `−1/iscale`), `err += (w·e)·e` (both), `0.1·is + nmax`, `sumlx += (x·w)·l`, `suml2 += (w·l)·l`, `slx = sumlx − (x·w)·L`, `sl2 = suml2 − (w·L)·L`, `slx += (w·x)·n`, `sl2 += (w·n)·n` | the acceptance test `slx²·suml2 > sumlx²·sl2` (four `fmul`s), `x·sl2/slx` |
| `quantize_q4_K` (impl inlined) | 1 | `sigma2 + x²` (`fmla.4s`) | `sum_x2`, `sumw`, `qw·sqrt(...)` |
| `make_qx_quants` (rmse 1 clone) | 5 | as without imatrix | |
| `quantize_q5_K` (impl inlined) | 1 | `sigma2 + x²` | as Q4_K |
| `quantize_q5_0` (impl inlined) | 2 | `sum_x2 += x²` (scalar `fmadd`), `sigma2 + x²` | |
| `quantize_row_q5_0_ref`, `quantize_row_q5_K_ref` | 0 | (q5_K_ref calls `make_qkx2_quants`) | `x·id + 16.5` |

The pinned definitions are FP_CONTRACT "GGUF quantisation (encoder)", weighted Q4_K / Q6_K / Q5_0 /
Q5_K and "Weights from an imatrix".

### Collecting an imatrix with rustmlx

Not implemented (a future item: ROADMAP.md, "Quantiser"; it is only needed to make imatrix quants
without llama.cpp). `rustmlx::imatrix::Imatrix::to_gguf_bytes` writes the GGUF format (llama-quantize
reads it: the 80-layer tests below feed the same rustmlx-written imatrix to both quantisers), so a
collector would only need the per-linear-input Σx² and row counts. It would follow
`llama-imatrix`'s statistic definition (Σx² per input column of each `blk.*` matmul input, f32
accumulation, rows counted per call, batches under 16 tokens skipped), but not its bits: the
activations come from rustmlx's forward pass, not llama.cpp's (whose k-quant matmuls quantise
activations to 8 bits), so the values would differ slightly.

## Safetensors input (`convert_hf_to_gguf.py`)

`rustmlx::hf_to_gguf` converts `LlamaForCausalLM`, `Qwen2ForCausalLM` and `Qwen3ForCausalLM`
directories (dense, F16/BF16/F32 safetensors, byte-level BPE `tokenizer.json`) to F32/F16/BF16 GGUF.
llama.cpp 1579b02 splits the converter into `convert_hf_to_gguf.py` plus `conversion/` (`base.py`,
`llama.py`, `qwen.py`) and `gguf-py/gguf/` (`gguf_writer.py`, `vocab.py`, `metadata.py`,
`utility.py`, `quants.py`, `tensor_mapping.py`). What it does for these architectures, and what we
reproduce:

- **hparams** come from `AutoConfig.from_pretrained(dir).to_dict()` (`base.py` 1857), so
  transformers 4.57's defaults matter: LlamaConfig fills `head_dim` (hidden/heads) and
  `num_key_value_heads` (heads); Qwen2/Qwen3Config default `num_key_value_heads` to 32 and Qwen3's
  `head_dim` to 128. We fill llama's as transformers does and **refuse** a qwen config without
  `num_key_value_heads`, or a Qwen3 config without `head_dim`, rather than guess. Other defaults
  used: `max_position_embeddings` 2048 (llama) / 32768, `rms_norm_eps` 1e-6, `rope_theta` 10000.
- **Metadata order** (`ModelBase.prepare_metadata` `base.py` 1754, `TextModel.set_gguf_parameters`
  2012, `LlamaModel.set_gguf_parameters` `llama.py` 165): `general.architecture`, `general.type =
  "model"`, `general.sampling.*` from `generation_config.json` (top_k and penalty_last_n i32, the
  rest f32), `general.name`, [`general.basename`, `general.finetune`, ...], `general.size_label`,
  `{arch}.block_count`, `.context_length`, `.embedding_length`, `.feed_forward_length`,
  `.attention.head_count`, `.attention.head_count_kv`, `.rope.freq_base` (f32),
  `.attention.layer_norm_rms_epsilon` (f32), `.attention.key_length` / `value_length` (if `head_dim`),
  `general.file_type` (0 F32, 1 F16, 32 BF16), llama only `llama.vocab_size` and
  `llama.rope.dimension_count`, `general.quantization_version`, (llama, if tokenizer_config has
  `add_prefix_space`) `tokenizer.ggml.add_space_prefix`, then the tokenizer.
- **Names and tensors** (`tensor_mapping.py`): `model.embed_tokens` → `token_embd`, `lm_head` →
  `output`, `model.norm` → `output_norm`, `model.layers.N.{input_layernorm, self_attn.{q,k,v,o}_proj,
  self_attn.{q,k}_norm, post_attention_layernorm, mlp.{gate,up,down}_proj}` → `blk.N.{attn_norm,
  attn_q, attn_k, attn_v, attn_output, attn_q_norm, attn_k_norm, ffn_norm, ffn_gate, ffn_up,
  ffn_down}`. `rotary_emb.inv_freq` is dropped. `output.weight` exists exactly when `lm_head.weight`
  does (`tie_word_embeddings` is not consulted).
- **Order**: shards in sorted file-name order (the index's file set, `base.py` 268), each shard's
  tensors sorted by name (`utility.py` 331), so `layers.10` precedes `layers.2`.
- **Types** (`base.py` 1660-1701): 1-D tensors, `*_norm.weight` and names not ending in `.weight`
  (biases) are F32; matrices take `--outtype`. BF16 sources go through f32 (exact); F16 output is
  numpy `astype(float16)` (round to nearest even, overflow to inf); BF16 output is
  `(n + 0x7fff + ((n >> 16) & 1)) >> 16` (round to nearest even). We refuse non-finite weights.
- **llama Q/K permutation** (`LlamaModel.permute`, `llama.py` 176; applied in `modify_tensors` 267):
  `w.reshape(n_head, 2, rows/n_head/2, ...).swapaxes(1, 2)` for q (and its bias) with the head count
  and for k with the KV head count. Qwen2/Qwen3 are not permuted.
- **Tokenizer** (`_set_vocab_gpt2` `base.py` 2586, `get_vocab_base` 2169, `SpecialVocab`
  `vocab.py` 50-414): `tokenizer.ggml.model = "gpt2"`; `.pre` from the fingerprint (below);
  `.tokens` for ids 0..vocab_size (`[PAD{i}]`, type 5, for missing ids); `.token_type` (i32: 1 normal,
  3 control for added tokens that are special or look special (`<|...|>`, ...), 4 user-defined for
  the other added tokens, with `▁` replaced by a space); `.merges` (strings, or pairs joined by a
  space with spaces inside a part written as U+0120); special ids (u32) from tokenizer_config's
  `{bos,eos,unk,sep,pad,mask}_token` resolved through `added_tokens`, then config.json's
  `*_token_id` (lists ignored), in that insertion order; `add_bos/eos/sep_token` from the
  post-processor (ByteLevel sets bos/eos false; TemplateProcessing sets bos true when its first
  token is the bos, and sep from the pair template) then tokenizer_config; `tokenizer.chat_template`
  (`chat_template.jinja` > `chat_template.json` > tokenizer_config); `.normalizer.nfc`;
  `.clean_spaces`. Llama checkpoints must declare `tokenizer_class: PreTrainedTokenizerFast` (as
  Llama 3 repos do): otherwise `AutoTokenizer` picks `LlamaTokenizerFast`, which adds a default
  `<unk>` token to the vocabulary.
- **Pre-tokenizer fingerprint** (`get_vocab_base_pre` 2215): SHA-256 of Python's `str()` of
  `tokenizer.encode(chktxt)` (special tokens included). Supported: `0ef9807a...` llama-bpe (Llama 3),
  `e636dc30...`, `d4540891...`, `6e040dfe...` qwen2. We compute it with rustmlx's tokenizer.json
  implementation and a zero-dependency SHA-256. The converter's `tokenizer` is transformers'
  `AutoTokenizer`, which (4.57.6, `PreTrainedTokenizerFast.__init__`) rebuilds a **top-level**
  pre-tokenizer that has an `add_prefix_space` key with `tokenizer_config.json`'s
  `add_prefix_space` (default false; a non-boolean value makes the rebuild fail, which it ignores);
  a `Sequence` keeps its nested ByteLevel's flag. We apply the same override before hashing
  (`dir_pre_tokenizer_hash`). `--pre llama-bpe|qwen2` (ours only) names the
  pre-tokenizer for a tokenizer whose fingerprint is not in the table (the converter refuses those).
- **`general.name` and friends** (`hf_to_gguf::metadata`, a port of gguf-py `metadata.py`
  `Metadata.load` / `apply_metadata_heuristic` / `get_model_id_components` / `id_to_title` /
  `set_gguf_meta_model`, and `base.py` `prepare_metadata`). First set wins:
  1. The `README.md` model card's YAML front matter: `name`/`model_name`, `author`/`model_author`/
     `model_creator`, `version`, `organization`, `description`, `finetune`, `basename`/`model_type`,
     `size_label`, `url`/`doi`/`uuid`/`repo_url` (written as `general.source.*`), `license` (a list
     joined by `,`), `license_name`, `license_link`; `tags` + `pipeline_tag` and `languages` +
     `language` are appended; `base_model` and `datasets` (strings, Hugging Face ids or URLs) become
     `general.base_model.N.*` / `general.dataset.N.*` with a count.
  2. `_name_or_path` in `config.json`, if it has at most one `/`: the name (title-cased), the
     organization, and the basename, finetune, version and size label from its dashed parts.
  3. The directory's last path component as given (Python's `Path.name`: `.` gives an empty name,
     which is not written), parsed the same way. So `--input .` (or `dir/.`) takes nothing from
     the directory's real name, exactly as `convert_hf_to_gguf.py .` does; without a card or
     `_name_or_path` it writes no `general.name`. Pass `--name NAME`, or the directory's real
     path (`--input ../my-model`, `--input "$PWD"`), to get one.

  `--name` then replaces `general.name` only, and `general.size_label` falls back to the parameter
  count (`utility.py` 21). The dashed-name parser follows the Python rules exactly: version parts
  (`v1.2`, `iter3`, `2507`), quant types (`Q4_K_M`, `BF16`), size labels after the first part
  (`7B`, `8x7B`, `A3B`, `small`, ...; `7b1` → `7.1B`; a size more than 7/8 away from the parameter
  count is a context length and joins the finetune, lower-cased), `chat`/`instruct`/`vision`/
  `lora` finetunes, and the basename from the leading parts. Empty strings are not written.

  **YAML.** We read a subset of YAML: top-level `key: value` lines with plain, quoted or one-line
  `[flow]` values, and block sequences of scalars, typed as PyYAML's `safe_load` types them
  (`yes`, `1.0`, `0x1f` are not strings), with the converter's two text fixes (`- no` quoted, tabs
  to two spaces). A plain value may also start on, or continue onto, indented lines
  (`base_model:` then `  Qwen/Qwen3-0.6B`); it is folded as PyYAML's `scan_plain` folds it (lines
  trimmed, one line break → a space, `n` blank lines → `n` newlines, a comment ends it). An
  indented block whose first line is `key:` is a nested mapping. Keys the converter does not read
  are skipped without being parsed (nested `model-index`, `widget`, `extra_gated_*` block
  scalars). A key it does read whose value is outside the subset (block scalar `|`/`>`, nested
  mapping, multi-line quoted or flow scalar, a mapping as a `base_model` entry, a date-like
  scalar) or that PyYAML rejects (a value starting with `,`, `]` or `}`, a quoted key followed by
  `:` and no space, a flow item containing `?`, `[`, `{` or `}`, text after a comment inside a
  multi-line scalar, `key: value` on a continuation line) is **refused** with an error, as is a
  non-string where the converter would write a string (it crashes on those). Character classes are ASCII where
  Python's are Unicode (`\d`, `isdecimal`), which only matters for non-ASCII digits in a name.

  **Evidence.** `scripts/gen_hf_metadata_fixtures.py` runs gguf-py's code on 317 cases (59 dashed
  directory names × 3 parameter counts, 12 `_name_or_path` values, 52 model cards including
  Qwen3- and Llama-3.1-style ones, CRLF, BOM, duplicates, values on the next line, folded
  multi-line scalars, 21 cards PyYAML rejects, `--name`) and 89 YAML scalars; the unit test
  `hf_to_gguf::metadata::agrees_with_gguf_py` gets the same keys, values and order on all 263
  the converter writes outside the cards marked as beyond our subset, and refuses the other 54
  (50 it crashes on, 4 we do not parse). Eight synthetic
  checkpoints with such names, cards and `_name_or_path` values convert to whole files
  byte-identical to `convert_hf_to_gguf.py --outtype f16` (with its fingerprint check patched for
  the synthetic tokenizers). 14 mutants of the port (title-case exception, bloom notation, the 7/8
  rule, word-size removal, trailing-version basename, the `/` count, key order, the Norway fix,
  card key priority, base-model repo URL, non-string entries, empty strings, the size-label
  fallback, canonicalised directory names) are all caught by that test.
- **Refused**: other architectures, MoE, RoPE scaling (including llama3's generated `rope_freqs`
  tensor), sentencepiece (`tokenizer.model`) or byte-fallback tokenizers, rerankers and
  sentence-transformers directories, multimodal or quantised checkpoints, unknown tensors.

`quantize --input <dir> --type q4_k_m` converts losslessly to a temporary GGUF next to the output
(F16 if every matrix is F16, BF16 if every one is BF16, else F32) and quantises that; the result
equals `convert_hf_to_gguf.py --outtype f16|bf16` + `llama-quantize` for F16/BF16 checkpoints.

## Measurements

### Encoder against the library

The ignored test `reference/tests/gguf_quant_llama.rs` drives `scripts/ggml_quant_harness.c`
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

**Speed.** Ours is slower: 2.2 s for Q8_0, 7.9 s for Q6_K and 16 s for Q4_K_M on all cores,
against llama-quantize's 0.6 s, 1.1 s and 1.5 s. The encoder is the scalar reference; nothing is
vectorised. Speeding it up is deferred (ROADMAP.md, "Quantiser"): quantising is an offline step.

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

### Safetensors input

| Directory | Compared with | Result |
|---|---|---|
| Qwen3-Embedding-0.6B weights as an f16 HF directory (Qwen3 tokenizer) | `convert_hf_to_gguf.py --outtype f16` | whole file identical (1,197,624,960 bytes) |
| the same weights as bf16 | `--outtype f16`, `bf16`, `f32` | whole files identical |
| synthetic llama (F16, untied, permuted Q/K, sampling config, chat template), qwen2 (BF16, tied, biases), qwen3 (F32 tied; BF16 untied) | `--outtype f16/bf16/f32` (fingerprint patched: synthetic tokenizers) | 12 / 12 whole files identical |
| synthetic llama/qwen2/qwen3 with dashed names (`Qwen3-0.6B-Instruct-v2`, `Meta-Llama-3.1-8B-Instruct`, `tiny-7b-32k`, `Mixtral-8x7B-v0.1`, ...), Qwen3- and Llama-3.1-style model cards, base models, datasets and `_name_or_path` values | `--outtype f16` (fingerprint patched) | 8 / 8 whole files identical |
| the f16 directory, `--type q4_k_m --imatrix` | `convert_hf_to_gguf.py` + `llama-quantize --imatrix` | whole file identical |

The real-weight directories were built from the F16 GGUF (no bf16 HF checkpoint of a supported
architecture was on disk; the MLX one is 4-bit), so the f16 one is exactly those weights.

- **Logits.** The converted GGUF loads in rustmlx with logits bit-identical to loading the directory
  directly (F16 from the f16 directory, BF16 from the bf16 one; GPU, all 151,669 logits of a 6-token
  prompt), and the synthetic llama/qwen2/qwen3 conversions too, on CPU and GPU.
- **llama.cpp.** 20 greedy tokens from `llama-simple` on our converted F16 file, from rustmlx on the
  same file and from rustmlx on the directory agree for 3 / 3 prompts ("The capital of France is",
  "def fibonacci(n):", "Once upon a time, in a small village,").
- **Fingerprints.** The directory fingerprint equals transformers 4.57.6's on the Qwen3 tokenizer
  (`e636dc30...`, qwen2), the Llama 3 and Qwen fixtures, and the GPT-2-style fixture (top-level
  ByteLevel with `add_prefix_space: true`) with `tokenizer_config.json` absent, `false`, `true`,
  `null` or naming `GPT2TokenizerFast` (test `converter_fingerprint_follows_transformers_add_prefix_space`).
  An earlier note here said our tokenizer inserted the prefix space before a leading newline
  differently from Hugging Face's. That was wrong: our tokenizer.json encoding equals `tokenizers`
  0.23.3's (0 mismatches on 946 leading/trailing-whitespace strings, covering `\n`, `\t`, `\r\n`,
  U+0085, U+00A0, U+2028, U+3000 and others, on each of the five fixture tokenizers, with
  `add_prefix_space` true at the top level, true inside a `Sequence`, and false). The difference
  was transformers' override above, which the fingerprint now follows. Four mutants of the override
  (none, default true, `null` read as false, reaching into a `Sequence`) are caught.

## Reproducing

```sh
# encoder against the installed ggml-base
cc -O2 -o /tmp/qh scripts/ggml_quant_harness.c -L"$(brew --prefix ggml)/lib" -lggml-base -Wl,-rpath,"$(brew --prefix ggml)/lib"
RUSTMLX_GGML_QUANT_HARNESS=/tmp/qh cargo test --release -p reference --test gguf_quant_llama -- --ignored --nocapture
# whole model
llama-quantize --allow-requantize model-Q8_0.gguf /tmp/f16.gguf F16
for t in Q8_0 Q6_K Q4_K_M; do llama-quantize /tmp/f16.gguf /tmp/llama_$t.gguf $t; done
RUSTMLX_QUANT_SRC=/tmp/f16.gguf RUSTMLX_QUANT_LLAMA_Q8_0=/tmp/llama_Q8_0.gguf RUSTMLX_QUANT_LLAMA_Q6_K=/tmp/llama_Q6_K.gguf \
  RUSTMLX_QUANT_LLAMA_Q4_K_M=/tmp/llama_Q4_K_M.gguf cargo test --release -p rustmlx --test gguf_quantize -- --ignored --nocapture
# with an imatrix
llama-imatrix -m /tmp/f16.gguf -f calib.txt -o /tmp/imatrix.gguf -c 256 --no-ppl
for t in Q8_0 Q6_K Q4_K_M; do llama-quantize --imatrix /tmp/imatrix.gguf /tmp/f16.gguf /tmp/im_$t.gguf $t; done
RUSTMLX_QUANT_SRC=/tmp/f16.gguf RUSTMLX_IMATRIX=/tmp/imatrix.gguf RUSTMLX_QUANT_LLAMA_IM_Q4_K_M=/tmp/im_Q4_K_M.gguf \
  cargo test --release -p rustmlx --test gguf_quantize agrees_with_llama_quantize_imatrix -- --ignored --nocapture
# 70B rule and Q5_0 fallback (synthetic 80-layer models)
RUSTMLX_LLAMA_QUANTIZE=$(which llama-quantize) cargo test --release -p rustmlx --test gguf_quantize rule_70b -- --ignored --nocapture
# safetensors: convert_hf_to_gguf.py in a throwaway venv (transformers 4.57.6, torch, llama.cpp's gguf-py)
python convert_hf_to_gguf.py <dir> --outtype f16 --outfile /tmp/theirs.gguf
RUSTMLX_HF_DIR=<dir> RUSTMLX_HF_GGUF_F16=/tmp/theirs.gguf cargo test --release -p rustmlx --test hf_to_gguf -- --ignored --nocapture
# name / model-card metadata oracle (gguf-py from a llama.cpp checkout; PyYAML, numpy)
PYTHONPATH=<llama.cpp>/gguf-py python scripts/gen_hf_metadata_fixtures.py crates/rustmlx/tests/fixtures
cargo test --release -p rustmlx --lib agrees_with_gguf_py -- --nocapture
```
