# GGUF quantiser: research notes and measurements

rustmlx writes GGUF files of every type in the list below (the K-quant mixes, the IQ4 and legacy
types, MXFP4_MOE, pure single-type variants) from dense, hybrid or MoE F32/F16/BF16 weights in a
GGUF file or a Hugging Face safetensors directory, with or without an importance matrix (usage:
[quantize-guide.md](quantize-guide.md), flags: [CLI_QUANTIZE.md](CLI_QUANTIZE.md) §1.2):

```
rustmlx quantize --type TYPE \
  --input <model.gguf|hf-dir> --output <out.gguf> [--imatrix <imatrix.gguf|.dat>] [--name NAME] [--pre llama-bpe|qwen2|qwen35|deepseek-r1-qwen|pixtral] [--threads N] \
  [--tensor-type NAME=TYPE]... [--tensor-type-file FILE] [--leave-output-tensor] [--output-tensor-type T] [--token-embedding-type T]
```

This page started with Q8_0, Q4_K, Q6_K and the Q4_K_M mix on dense models, and most of its
derivation and measurements are of those; the later types, the other architectures' mix rules and
3-D per-expert imatrix weighting are pinned in [FP_CONTRACT_GGUF_QUANT_EXT.md](FP_CONTRACT_GGUF_QUANT_EXT.md)
and [FP_CONTRACT_GGUF_QUANT_IQ4_Q2.md](FP_CONTRACT_GGUF_QUANT_IQ4_Q2.md).

- `reference::gguf_quant`: the per-row encoder, pinned in FP_CONTRACT.md ("GGUF quantisation (encoder)") and [FP_CONTRACT_GGUF_QUANT_EXT.md](FP_CONTRACT_GGUF_QUANT_EXT.md) (`Q4_0`, `Q5_1`, `Q3_K`, K-mix rules, and 3-D per-expert imatrix).
- `rustmlx::gguf_quantize`: the tensor-type rules, per-tensor overrides (`PlanOverrides`) and the file driver. Types: `Q8_0`, `Q6_K`, `Q5_K_M`/`S`/`pure`, `Q4_K_M`/`S`/`pure`, `Q3_K_L`/`M`/`S`/`pure`, `Q2_K`/`S`/`pure`, `IQ4_NL`/`pure`, `IQ4_XS`/`pure`, `Q5_1`, `Q5_0`, `Q4_1`, `Q4_0`, `MXFP4_MOE`; the current flag table is [CLI_QUANTIZE.md](CLI_QUANTIZE.md) §1.2. The sections below record how each rule was derived; the scope list under "Refused or out of scope" is current.
- `rustmlx::gguf_write`: the GGUF writer.
- `rustmlx::imatrix`: imatrix files (GGUF and legacy `.dat`) and native collector (`rustmlx imatrix`), pinned in [FP_CONTRACT_IMATRIX.md](FP_CONTRACT_IMATRIX.md).
- `rustmlx::hf_to_gguf`: safetensors directory to GGUF (dense `Llama`/`Qwen2`/`Qwen3`, MoE `Qwen2Moe`/`Qwen3Moe`, and Qwen3.5 hybrid `Qwen35`/`Qwen35Moe`).

This document records how llama.cpp quantises, what has to match for the bytes to agree, and how
closely we match it.

**Reference pin.** The reference quantiser is Homebrew `llama.cpp` **1.2.0** (`llama-cli --version`:
`1.2.0 (build 13368, commit 7b923e60a)`, full commit `7b923e60af99239b876f33c192b736623ab573cf`),
linked against Homebrew `ggml` **1.3.0** (`libggml-base.1.3.0.dylib`), AppleClang 21.0.0, arm64.
The opt-in parity tests (`RUSTMLX_REF_QUANTIZE=/opt/homebrew/bin/llama-quantize`) are whole-file
byte-identical to it. 1.2.0 writes every tensor info with **4 dimensions, padded with 1s**; 1.1.1
wrote `ggml_n_dims` dimensions. So our quantiser writes padded headers (`GgufWriter::new_padded`).
Our GGUF reader drops trailing 1s (`ggml_n_dims`) only in a file where every tensor has 4
dimensions (1.2.0's padded layout). A file that wrote real dimensions keeps them, so a genuine
`[in, 1]` stays 2-D, e.g. a rank-1 LoRA's `lora_a` or XLM-R's one-row `token_types`. A padded file
cannot tell, as for ggml. The loaders that expect `[1, x]` (GGUF LoRA `lora_a`, BERT `token_types`)
restore it from `[x]`, so files of either layout load the same. Tensor
data and metadata did not change between the two versions on any parity test.

**Result (measured on 1.1.1, historical).** On Qwen3-Embedding-0.6B, our Q8_0, Q6_K and Q4_K_M
files were **byte-identical to `llama-quantize` 1.1.1's**, whole file included (metadata, tensor
directory and data), **with and without an imatrix** (GGUF or legacy `.dat`). The input was the
model's F16 copy. That run has not been repeated on 1.2.0; its tensor data and metadata are what the
synthetic 1.2.0 parity tests check. A Hugging Face directory of the same weights converts to a GGUF byte-identical to
`convert_hf_to_gguf.py`'s (F16, BF16 and F32), and directory to Q4_K_M with an imatrix is
byte-identical to `convert_hf_to_gguf.py` followed by `llama-quantize --imatrix`. Synthetic 80-layer
models reproduce llama.cpp's 70B rule (attn_v to Q5_K) and its Q4_K → Q5_0 fallback byte for byte.

## Sources

| What | Where |
|---|---|
| llama.cpp source read | `ggml/src/ggml-quants.c`, `ggml/src/ggml.c`, `ggml/src/ggml-impl.h`, `src/llama-quant.cpp` and `src/llama-model-loader.h` at commit **1579b02** (2026-12-04, "bump version to 1.1.1"). That is the commit of the installed Homebrew build: `llama-cli --version` prints `1.1.1 (build 12977, commit 1579b0254)`. |
| Other checkouts | The quantiser functions are textually identical at **312cf03** and **3a4d304**. This was checked function by function. |
| Binary measured | Historical: Homebrew `llama.cpp` 1.1.1, linked against Homebrew `ggml` 1.2.0 (`libggml-base.1.2.0.dylib`, poured bottle), AppleClang 21.0.0, arm64. Now pinned: `llama.cpp` 1.2.0 (build 13368, `7b923e60a`) with `ggml` 1.3.0 (see Reference pin above); the source and machine-code readings below were made on 1.1.1. |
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
  The encoder does the same (`reference::ops::ieee`, plain binary32), so subnormal inputs and
  intermediates match libggml-base byte for byte (`subnormal_rows_match_ggml`). It used to flush them
  (the GPU-semantics `reference::ops`). That was also 9-12x slower on the K-quants ([QUANTIZE_MEASUREMENTS.md](QUANTIZE_MEASUREMENTS.md), Speed).

## Determinism: the fma question

llama.cpp's quantiser is plain C float code, so its bits depend on the compiler. The question is
whether `a*b + c` is contracted into an fma. ggml's CMake sets no `-ffp-contract`, so AppleClang
applies its C default, **`-ffp-contract=on`**: contraction is allowed *within one expression*,
never across statements or across inlined calls such as `nearest_int`. Whether a contractible
expression is actually fused is then the optimiser's choice: clang emits `llvm.fmuladd`, which may
become one `fmadd` or a separate `fmul` and `fadd`. The only reliable answer is the machine code.

The functions were read in the Homebrew `libggml-base.1.2.0.dylib` of llama.cpp 1.1.1 (`otool -tV`;
historical, the 1.2.0 pin links `ggml` 1.3.0, whose output the parity tests match). The counts are of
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
this matters by unfusing one site at a time (the mutants in
[QUANTIZE_MEASUREMENTS.md](QUANTIZE_MEASUREMENTS.md)): each of `sum_x`, `D`, `diff` and
Q6_K's `sumlx` changes 0.3–1% of super-blocks, and fusing the unfused `sum_x2` changes 0.2%.

Two fused sites are **provably invisible**, Q4_K's `rmin + rdelta·is` and Q6_K's `nmax + 0.1·is`.
The fused and unfused results differ only for Q4_K's `is` = 7 and 9, and adding 15 rounds both to
the same f32 (test `candidate_grids_do_not_depend_on_fusion`).

**What stays uncertain.**

1. **Another llama.cpp build can quantise differently.** That includes another compiler, another
   clang version whose vectoriser splits or keeps different `fmuladd`s, `-ffp-contract=off/fast`,
   or a non-Apple target. Our encoder does not change; our agreement with that build is then
   unmeasured. `scripts/ggml_quant_harness.c` plus the ignored test
   `reference/tests/gguf_quant_reference.rs` re-measure it in seconds against any installed
   `libggml-base`.
2. **Subnormal intermediates** (no longer a difference). llama.cpp keeps them and, since Dec 2026,
   so do we (`reference::ops::ieee`). They arise for tiny values or weights, e.g. Q6_K's
   `w·x·l = x³·l` for |x| < 2⁻⁴². Subnormal inputs, tiny values and tiny weights match libggml-base
   byte for byte (`subnormal_rows_match_ggml`). The earlier flushing encoder could differ there, and
   it refused some tiny-weight blocks outright.

## `llama-quantize`'s type rules (Q4_K_M) and what we implement

These are from `llama_tensor_get_type_impl` (`llama-quant.cpp` 517) and its callers.

**The Q4_K_M rules as first derived** for the `llama`, `qwen2` and `qwen3` dense architectures
(the other mixes and architectures, listed under "Refused or out of scope" below, follow the same
function; their rules are in [FP_CONTRACT_GGUF_QUANT_EXT.md](FP_CONTRACT_GGUF_QUANT_EXT.md)):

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
  in that order**. The counters follow it, and so does our output (`gguf_quantize::reference_order`),
  whatever the input's order. (Before the safetensors path we kept the input order; inputs from
  `convert_hf_to_gguf.py`, sorted by Hugging Face name so `layers.10` comes before `layers.2`,
  showed the difference.)
- **Row-length fallbacks** (`tensor_type_fallback`, 487, `fallback_type_for` 461; applied even with
  `--pure`):
  - Q6_K becomes Q8_0, Q4_K becomes **Q5_0**, Q5_K becomes Q5_1, Q3_K and Q2_K become Q4_0,
    IQ4_XS becomes IQ4_NL (`gguf_quantize::plan` `fallback`).
  - A type with no 32-block fallback (Q8_0), or a row not divisible by 32, becomes F16.
- **Metadata** (3316–3318): every key is copied with its type tag.
  - `general.quantization_version = 2` (u32) and `general.file_type` (u32) are set:
    7 Q8_0, 15 Q4_K_M, 18 Q6_K (the other types write the reference's `LLAMA_FTYPE_*` value,
    e.g. 38 MXFP4_MOE). `q4_k` is an alias of `q4_k_m` (as in llama-quantize); our `q4_k_pure` (every tensor Q4_K) writes 15, as `--pure ... Q4_K_M` does.
  - The `split.*` keys are not handled; split files are not supported.
- **Required keys.** We refuse an input that lacks `general.architecture`, `{arch}.block_count`,
  `.context_length`, `.embedding_length`, `.attention.head_count` or `tokenizer.ggml.model`.

- **imatrix**: see "imatrix" below. Its metadata keys follow `general.file_type`.

**Refused or out of scope:**

- **K-quant mixes on other architectures.** The mixes (`q2_k`, `q2_k_s`, `q3_k_*`, `q4_k_s`/`m`,
  `q5_k_s`/`m`, `iq4_nl`, `iq4_xs`) are implemented for `llama`, `llama4`, `qwen2`, `qwen3`,
  `qwen2moe`, `qwen3moe`, `qwen35`, `qwen35moe`, `qwen4exp`, `gemma4`, `phi3`, `deepseek2`, `kimi_k2`,
  `mistral4`, `glm4_moe_lite`, `glm_moe_dsa`, `gpt-oss` and `mistral3`, and refused for any other
  `general.architecture` (e.g. falcon). The pure types, `q6_k`, `q8_0`, the legacy types and
  `mxfp4_moe` work for any architecture.
- `--include-weights` / `--exclude-weights`.
- **Encoders.** Written: Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, Q2_K..Q6_K, IQ4_NL, IQ4_XS, MXFP4, Q1_0, Q2_0, PTQ1_0, F16, BF16,
  F32 (NVFP4 blocks encode too, but `--tensor-type` refuses it: a file needs the `.scale` tensors this tool does not write).
  Other types (IQ1/IQ2/IQ3, TQ) can be read, not written; a `--tensor-type` naming one is
  refused.
- **Other llama-quantize options:** `--prune-layers`, `--keep-split`, `--target-bpw`, and
  requantising already-quantised inputs (`--allow-requantize`). A quantised input tensor is an
  error. (`--tensor-type`, `--tensor-type-file`, `--leave-output-tensor`, `--output-tensor-type`
  and `--token-embedding-type` are implemented.)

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

**Fused sites** (`otool -tV` on Homebrew `libggml-base.1.2.0.dylib`, llama.cpp 1.1.1; historical):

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

`rustmlx imatrix` (`examples/imatrix.rs`, `rustmlx::imatrix::collect_imatrix`; flags in
[CLI_QUANTIZE.md](CLI_QUANTIZE.md) §1.1, contract in [FP_CONTRACT_IMATRIX.md](FP_CONTRACT_IMATRIX.md))
collects the imatrix natively from an HF directory or a GGUF, GPU and CPU bit-identical, with 3-D
per-expert entries on MoE layers; it refuses Qwen4, Inkling 2, Muse-Glimmer and Gemma 4 models.
`Imatrix::to_gguf_bytes` writes the GGUF format, which llama-quantize also reads (the 80-layer
tests in [QUANTIZE_MEASUREMENTS.md](QUANTIZE_MEASUREMENTS.md) feed the same rustmlx-written
imatrix to both quantisers), and `to_legacy_bytes` the `.dat` one. It follows `llama-imatrix`'s
statistic definition (Σx² per input column of each `blk.*` matmul input, f32 accumulation, rows
counted per call), but not its bits: the activations come from rustmlx's forward pass, not
llama.cpp's (whose k-quant matmuls quantise activations to 8 bits), so the values differ slightly.

## Safetensors input (`convert_hf_to_gguf.py`)

Moved to [QUANTIZE_SAFETENSORS.md](QUANTIZE_SAFETENSORS.md): what `rustmlx::hf_to_gguf` reproduces of
`convert_hf_to_gguf.py` (tensors, hyper-parameters, the tokenizer, the **Pre-tokenizer fingerprint**,
**`general.name` and friends**), and its measurements.

## Measurements

Moved to [QUANTIZE_MEASUREMENTS.md](QUANTIZE_MEASUREMENTS.md): the encoder against the library,
whole models against `llama-quantize`, loading our files, the tests and mutation checks (the mutants), imatrix, Q5 and
the 70B rule, and the commands to reproduce them (Reproducing).

## Reproducing

The commands are in [QUANTIZE_MEASUREMENTS.md](QUANTIZE_MEASUREMENTS.md#reproducing).
