# FP Contract: Quantised Matmul Family, MLX Affine & GGUF Decode

Part of [FP_CONTRACT.md](../FP_CONTRACT.md).

## Quantised matmul family: f32 weights in the chain, pinned K segments

**A documented definition change (v2).** It applies to every matmul over quantised weights:
`quantized_matmul` (MLX affine; `qmatvec`, `qmatvec_mr2`, `qmatmul`), `gguf_matmul` (every GGUF format; `gguf_qmatvec`, `gguf_qmatvec_n8`,
`gguf_qmatvec_mr2`, `gguf_qmatvec_mr4`, `gguf_qmatmul`), `gather_qmatmul` (quantised MoE experts; `gather_qmatvec`, `gather_qmatmul`) and
`gather_gguf_matmul` (GGUF MoE experts; `gather_gguf_qmatvec`, `gather_gguf_qmatmul`, and the decode gate + up `gather_gguf_qmatvec_swiglu`), in every schedule (`rx_qmv_row` and narrow-`N` `rx_qmv_row_n8` single-row matrix-vector, `rx_qmv_mr` multi-row matrix-vector, and `rx_mm_tiles` prefill tiles alike). Outputs differ from earlier versions: for
bf16/f16 activations through rule 1 (MLX affine models such as the 4B, GGUF files with an F16/BF16
embedding), and for every model through rule 2 whenever K > 256. Nothing else changes: dense
`matmul`, the dense `gather_matmul`, attention, the LoRA adapter matmuls and the stand-alone
`dequantize` / `gguf_dequantize` ops (stored tensors, still rounded to their dtype) keep their
definitions.

For one output `y[i, n]` with activation row `x` (dtype T, length K) and quantised weight row `n`:

1. **Weights stay f32.** `w_k = dequant_f32(W)[n, k]`: the format's dequantisation formula evaluated in f32
   with `reference::ops`, **without** the final rounding R to the activation dtype. Affine:
   `w = fma(load(scale), q, load(bias))` (scale and bias widened exactly from their stored dtype). GGUF:
   the formula listed under "Dequantisation" before its R (`reference::gguf::dequant_f32`). For f32
   activations R was already the identity, so rule 1 alone changes no f32 bit.
2. **Segments.** `S = 256` (`reference::linalg::QSEG`; one K-quant super-block, a multiple of every
   affine group (32/64/128) and every GGUF block (32/256), so a scale group never straddles a segment).
   Segment `s` (0 ≤ s < ceil(K/S)) holds k in `[s·S, min(K, (s+1)·S))`; when S does not divide K the last
   segment is shorter, and K < S is a single segment.
3. **Segment chains.** `p_s = +0; for k in segment s, in order: p_s = fma(load(x_k), w_k, p_s)`, each
   chain from +0 (`ops::fma`: one rounding per step, DAZ/FTZ).
4. **Fold.** A **sequential left fold in ascending segment order**, never a tree:
   `acc = p_0; for s in 1..: acc = add(acc, p_s)` (`ops::add`), with **no intermediate rounding** (every
   `p_s` and `acc` is f32; rule 5 is the only rounding). The matrix-vector kernel's threadgroup partials
   are combined the same way: one lane per column adds them in segment order, round after round of
   segments. Equivalent forms (same bits for every input): starting from `acc = -0` (the identity of
   `add` for every value that is not f32-subnormal, including ±0, ±inf and NaN, and a chain result is
   never subnormal under FTZ; kernels use it), and either operand order of one `add` (IEEE addition is
   commutative), so any order of exactly 2 segments or of the first two. Orders that move a later
   segment differ on some inputs (kill matrix: docs/MUTATION.md).
5. **Store.** `y = R_T(acc)`: the only rounding to T.

So `y = R_T(fold_s chain_s(load(x_k), dequant_f32(w_k)))`, and for K ≤ 256 `y = R_T(chain_k(...))`, the old
chain with f32 weights.

- **One definition for every row count.** The bits of an output depend only on its own x row and weight
  row: never on M, the batch, the number of rows in the call, the kernel chosen (single-row matrix-vector
  for 1 row, multi-row matrix-vector `rx_qmv_mr` up to `QMV_MAX_ROWS`, tiled above; the gathered decode
  schedule up to 32 rows) or its tile shape. Hence cached decode ==
  prefill, a batched (or padded) row == the same row alone, and training (prefill-shaped) computes the
  same function as inference.
- **The unfused graph.** `y = astype(fold_s(matmul(f32(x)[.., seg s], dequant_f32(W)[:, seg s].T)), T)` with
  the f32 `add`s in segment order: every op is an existing T2 op (a dense f32 matmul over a K-slice is
  exactly `p_s`), so the fused kernels are checked against this graph bit for bit.
- **No other split.** This is the only split-K in the runtime: S and the fold order are pinned, there are no
  atomics, and dense matmul stays one chain per output.
- **Kernels** (each a schedule of the definition above):
  - matrix-vector (`rx_qmv_row` for 1 row: `qmatvec`, `gguf_qmatvec`, the gathered kernels; `rx_qmv_row_n8` for 1 row
    with `N <= 1024`: `gguf_qmatvec_n8`, packing 8 columns × 4 segments per simdgroup so narrow-`N`, deep-`K`
    projections launch 4× more threadgroups and fold up to 32 segments per round; `rx_qmv_rows`
    runs `rx_qmv_row` for two weight matrices over one staged x; `rx_qmv_mr<MR, XSTAGE>` for `MR = 2` (`XSTAGE = 256`:
    `qmatvec_mr2`, `gguf_qmatvec_mr2`) and `MR = 4` (`XSTAGE = 128`: `gguf_qmatvec_mr4`), staging `XSTAGE`-float
    windows of `MR` x rows per simdgroup in a shared 16 KiB threadgroup buffer so each packed weight word is loaded
    and dequantised once across up to `MR` rows while accumulating each row's `S = 256` segment chain and
    single-barrier left fold in exact segment order): one lane per
    (output column, segment); 32 lanes of a simdgroup take 32 columns of the same segment, the simdgroups
    of a threadgroup take consecutive segments; each lane loads, dequantises and chains its own segment;
    the partials go through threadgroup memory and one lane per column folds them in segment order
    (rounds of up to 8 segments when K > 2048);
  - tiled (`rx_mm_tiles` with segment size S, every quantised prefill path): each thread's chains restart
    at +0 at every segment boundary (every 16th k tile) and are added into a running f32 total there (the
    left fold), so one extra accumulator per output is live.
- **Autodiff is unchanged:** `quantized_matmul`, `gguf_matmul` and `gather_qmatmul` still differentiate
  w.r.t. x only, `dx = g @ W` with W the *stored* dequantised weights (`dequantize` in x's dtype, a
  tensor), as a dense matmul over N. For f32 activations this is the transpose of the forward's weights
  exactly; for bf16/f16 it uses the weights rounded to T (as before), not the f32 values of rule 1.
- **Accuracy.** Rule 1 removes one rounding per weight; rule 2 shortens the error-accumulating chain from
  K to S terms plus a fold of ceil(K/S) terms. Measured against f64 on real Qwen3-VL-4B 4-bit layers
  (`examples/qmm_quality`; docs/PERFORMANCE.md, "Performance analysis", split-K round): the f32 accumulator's
  mean error fell from about 1e-3 to about 1e-7 of the outputs' RMS, and the stored bf16 outputs' from
  1.2-1.7e-3 to 0.9-1.1e-3 (the floor of rounding the exact value to bf16).
- Evidence: `rustmlx/tests/quant.rs`, `gguf_quant/`, `moe_ops.rs` (GPU == CPU == the unfused graph above
  == an independent host oracle, for every format in f32/f16/bf16; decode and prefill shapes, M = 16 and 17,
  K a multiple of S, K not a multiple of S, K < S; batched and strided x), the model, LoRA and MoE tests
  (cached decode == prefill, batched == single). Mutants caught: the merge-step kill matrix
  (`tests/qmm_mutants.rs`, docs/MUTATION.md); S changed on one side, the dequantised weight rounded to T
  again, decode and prefill segmented differently.

## Quantised matmul (`reference::quant` ↔ `quant.metal`)

- **Format (MLX-compatible):** W [N, K] is quantised along K in groups of 32/64/128 at 4 or 8 bits, packed
  little-endian into u32 words (value j of a word at bits `[j·bits, (j+1)·bits)`), giving `wq` [N, K·bits/32].
  `scales` and `biases` are [N, K/group] in the model dtype.
- **Dequantisation:** `w[n,k] = R(fma(scale, q, bias))`, a single FMA rounded to the dtype as a stored
  dequantised weight would be. `q` converts to f32 exactly.
- `quantized_matmul(x, w)` is defined by "Quantised matmul family" above: f32 weights
  `fma(scale, q, bias)` in 256-element segment chains folded in order, one rounding to x's dtype. (Before
  v2 it was `matmul(x, dequantize(w).T)`, one chain over the rounded weights.) This gives MLX *format*
  compatibility, not MLX bit compatibility. `dequantize` itself still rounds: `R(fma(scale, q, bias))`.
- `rustmlx::quantize` (host side, deterministic, uses only `ops`): bias = group min, scale = (max - min) /
  (2^bits - 1) (1 for a constant group), both rounded to the dtype; then `q = clamp(rint((w - bias) / scale))`
  using the rounded parameters. Non-finite weights, and groups whose range or rounded parameters are not
  finite in the dtype, are rejected. Round-trip error is at most half a step (`s/2`) for f32. For f16/bf16
  it is at most `s/2 + (2^bits - 1)·|range/(2^bits - 1) - s| + |min - b|` (clamping after the scale and
  bias are rounded) plus the final rounding of the result to the dtype. For 8-bit bf16 that is about one
  step, not half (measured 0.8 on uniform data).
- Evidence: `rustmlx/tests/quant.rs`, and `reference::quant` tests for the bound in each dtype. In 3 dtypes × {4, 8} bits × {32, 64, 128} groups × decode and prefill
  shapes, dequantize equals the reference oracle and fused equals unfused on both streams, plus batched
  inputs. A two-rounding dequant (`s*q + b`) is detected. Since the fused and unfused kernels share the
  dequant helper, the oracle and CPU-stream comparisons are what guard the formula.

## GGUF quantisation (`reference::gguf` ↔ `gguf.metal`)

Source of the formats: llama.cpp `ggml/src/ggml-common.h` (`block_q8_0`, `block_q4_K`, `block_q6_K`) and
`ggml/src/ggml-quants.c` (`dequantize_row_q8_0`, `dequantize_row_q4_K`, `get_scale_min_k4`,
`dequantize_row_q6_K`), read at commit `39e0748` (2026-12); Q6_K (and `ggml-metal.metal`'s `dequantize_q6_K`)
read at commit `312cf03` (2026-12). The other types (`block_q2_K`, `block_q3_K`, `block_q5_K`, `block_q4_0`,
`block_q4_1`, `block_q5_0`, `block_q5_1`, `block_iq4_nl`, `block_iq4_xs`, `kvalues_iq4nl`, and their
`dequantize_row_*`; `ggml-metal.metal`'s `dequantize_*`) were also read at `312cf03`. `llama-quantize ... F32`
dequantises through `ggml.c`'s `type_traits[t].to_float`, which is exactly these C functions for every type here.
**Our reference defines the bits**; agreement with llama.cpp is a reported bound.

- **Blocks (GGUF, little-endian, packed, no padding).** A GGUF tensor with `ne = [K, N]` (K innermost) is N
  rows of K/QK blocks each, rows back to back; in rustmlx shape order it is `[N, K]` (the last axis is the
  quantised one, K a multiple of QK).
  - **Q8_0**: QK = 32, 34 bytes: `d` (f16), then `qs[32]` (int8, two's complement). Element `i` of the block
    is `qs[i]`.
  - **Q4_K**: QK = 256, 144 bytes: `d` (f16), `dmin` (f16), `scales[12]`, `qs[128]`. Byte `qs[32c + l]`
    (c in 0..4, l in 0..32) holds element `64c + l` in its low nibble and element `64c + 32 + l` in its high
    nibble. Element `e` belongs to sub-block `j = e / 32`, whose 6-bit scale and min are
    `get_scale_min_k4(j)`: for j < 4, `sc = scales[j] & 63`, `m = scales[j+4] & 63`; for j ≥ 4,
    `sc = (scales[j+4] & 0xF) | ((scales[j-4] >> 6) << 4)`, `m = (scales[j+4] >> 4) | ((scales[j] >> 6) << 4)`.
  - **Q6_K**: QK = 256, 210 bytes: `ql[128]` (low 4 bits), `qh[64]` (high 2 bits), `scales[16]` (int8, two's
    complement), `d` (f16, last). Element `e = 128h + 32t + l` (h in 0..2, t in 0..4, l in 0..32) has the
    6-bit `q = lo | (hi << 4)` with `lo = ql[64h + 32(t & 1) + l]`'s low nibble for t < 2 and high nibble for
    t ≥ 2, and `hi = (qh[32h + l] >> 2t) & 3`. Its scale is `scales[e / 16]` (16 sub-blocks of 16).
  - **Q5_K**: QK = 256, 176 bytes: `d`, `dmin` (f16), `scales[12]` (as Q4_K), `qh[32]`, `qs[128]`. Element
    `e` has the 5-bit `q = lo | (hi << 4)`: `lo` is element e's nibble in `qs` exactly as for Q4_K, and
    `hi = (qh[e mod 32] >> (e / 32)) & 1`. Sub-block `j = e / 32`, (sc, m) = `get_scale_min_k4(j)`.
  - **Q3_K**: QK = 256, 110 bytes: `hmask[32]`, `qs[64]`, `scales[12]`, `d` (f16, last). Element
    `e = 128h + 32t + l` (h in 0..2, t in 0..4, l in 0..32) has `lo = (qs[32h + l] >> 2t) & 3` and the high
    bit `hb = (hmask[l] >> (4h + t)) & 1 = (hmask[e mod 32] >> (e / 32)) & 1`; its signed 3-bit value is
    `q = lo - (hb ? 0 : 4)` in [-4, 3]. Scale `i = e / 16` (16 sub-blocks of 16) is 6 bits,
    `s = low4 | (high2 << 4)` with `low4 = scales[i] & 0xF` for i < 8 and `scales[i - 8] >> 4` for i ≥ 8,
    `high2 = (scales[8 + i mod 4] >> 2(i / 4)) & 3` (what the `kmask1`/`kmask2` shuffle in
    `dequantize_row_q3_K` computes), used as `s - 32` in [-32, 31].
  - **Q2_K**: QK = 256, 84 bytes: `scales[16]`, `qs[64]`, `d`, `dmin` (f16). Element `e = 128h + 32t + l`
    has `q = (qs[32h + l] >> 2t) & 3`; scale byte `scales[e / 16]` holds the 4-bit scale (low nibble) and
    4-bit min (high nibble).
  - **Q4_0** (QK = 32, 18 bytes: `d`, `qs[16]`), **Q4_1** (20 bytes: `d`, `m` (f16), `qs[16]`), **IQ4_NL** (18
    bytes, as Q4_0): element `j < 16` is the low nibble of `qs[j]`, element `j + 16` its high nibble.
    **Q5_0** (22 bytes: `d`, `qh[4]`, `qs[16]`), **Q5_1** (24 bytes: `d`, `m`, `qh[4]`, `qs[16]`): the same
    nibbles, plus the fifth bit of element `e` = bit `e` of `qh` read as a LE u32.
  - **IQ2_XXS**: QK = 256, 66 bytes: `d` (f16), `qs[64]` (8 sub-blocks `ib32` of 32 weights, each 8 bytes = two LE u32 words `aux0`, `aux1`). Bytes `l` (`0..4`) of `aux0` are four 8-bit indices into `iq2xxs_grid[256]` (each `u64` packs eight positive magnitudes from `{8, 25, 43}` in LE byte order); bits 28..31 of `aux1` hold the 4-bit sub-block scale `sc`, and bits `7l .. 7l+6` (`l` in `0..4`) hold the low 7 sign bits `s7` of 8 weights, parity-completed to `signs8 = s7 | ((popcount(s7) & 1) << 7)` (`ksigns_iq2xs[s7]`).
  - **IQ2_XS**: QK = 256, 74 bytes: `d` (f16), `qs[64]` (32 LE u16 words `q16`, one per 8 weights: bits `0..8` are a 9-bit index into `iq2xs_grid[512]`, bits `9..15` are 7-bit `s7` completed via `ksigns_iq2xs`), `scales[8]` (one byte per 32 weights: low nibble = 4-bit scale of the first 16 weights, high nibble = 4-bit scale of the second 16 weights). Each `u64` entry of `iq2xs_grid[512]` packs eight positive magnitudes from `{8, 25, 43}` in LE byte order.
  - **IQ2_S**: QK = 256, 82 bytes: `d` (f16), `qs[32]` (low 8 bits of 32 10-bit indices into `iq2s_grid[1024]`, one per 8 weights), `signs[32]` (explicit 8-bit sign masks, one byte per 8 weights), `qh[8]` (one byte per 32 weights: bits `2l .. 2l+1` are bits `8..9` of group `4·ib32 + l`'s 10-bit grid index), `scales[8]` (as `IQ2_XS`, 4-bit scale per 16 weights). Each `u64` entry of `iq2s_grid[1024]` packs eight positive magnitudes from `{8, 25, 43}` in LE byte order.
  - **IQ3_XXS**: QK = 256, 98 bytes: `d` (f16), `qs[64]` (64 8-bit grid indices into `iq3xxs_grid[256]`, one per
    4 weights), `scales_and_signs[32]` (8 LE u32 words `aux32`, one per 32-weight sub-block). Bits 28..31 of
    `aux32` hold the 4-bit sub-block scale `l_s`, and bits `7l .. 7l+6` (l in 0..4) hold the low 7 sign bits `s7`
    of 8 weights, completed to 8 bits with even total popcount (`signs8 = s7 | ((popcount(s7) & 1) << 7)`,
    llama.cpp's `ksigns_iq2xs[s7]`). Each `u32` entry of `iq3xxs_grid[256]` packs four positive magnitudes from
    `{4, 12, 20, 28, 36, 44, 52, 62}` in LE byte order.
  - **IQ3_S**: QK = 256, 110 bytes: `d` (f16), `qs[64]` (low 8 bits of 64 9-bit grid indices into
    `iq3s_grid[512]`, one per 4 weights), `qh[8]` (bit `g mod 8` of `qh[g / 8]` is bit 8 of group `g`'s index),
    `signs[32]` (bit `e mod 8` of `signs[e / 8]` is element `e`'s sign bit), `scales[4]` (4-bit scale `sc` per
    32-weight sub-block `b`: low nibble for even `b`, high nibble for odd `b`). Each `u32` entry of
    `iq3s_grid[512]` packs four positive magnitudes from `{1, 3, 5, 7, 9, 11, 13, 15}` in LE byte order.
  - **IQ4_XS**: QK = 256, 136 bytes: `d` (f16), `scales_h` (LE u16), `scales_l[4]`, `qs[128]`. Element
    `e = 32b + 16u + j` (b in 0..8, u in 0..2, j in 0..16) is nibble u (low, then high) of `qs[16b + j]`; the
    6-bit scale of sub-block b is `ls = ((scales_l[b / 2] >> 4(b mod 2)) & 0xF) | (((scales_h >> 2b) & 3) << 4)`.
    IQ4_NL and IQ4_XS map a nibble n through `kvalues_iq4nl[16] = {-127, -104, -83, -65, -49, -35, -22,
    -10, 1, 13, 25, 38, 53, 69, 89, 113}`.
  - **MXFP4** (ggml_type 39, OCP MX): QK = 32, 17 bytes: `e` (E8M0), `qs[16]` (E2M1 nibbles, Q4_0 order).
    Planes: 4-bit `qs` [N, K/8] (MLX order), meta 16-bit holding `e`. A nibble n maps through `kvalues_mxfp4[16] = {0, 1, 2, 3, 4,
    6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12}` (E2M1 doubled; -0 reads +0) and the scale is
    `GGML_E8M0_TO_FP32_HALF(e)` = 2^(e - 128) (f32 bits `(e - 1) << 23`, subnormal `0x00200000 << e` for e < 2;
    e = 0xff is 2^127, not NaN).
  - **NVFP4** (ggml_type 40, NVIDIA FP4): QK = 64, 36 bytes: `d[4]` (UE4M3, one per 16 weights), `qs[32]` (E2M1
    nibbles; in each 16-weight group element j < 8 is the low nibble of byte j, element j + 8 its high nibble).
    Planes (PER 8): `qs` U32 [N, K/8] nibbles in element order; meta U32 [N, K/16] = the f32 bits of
    `mul(ue4m3(d), s)`, `ue4m3(x)` = the unsigned E4M3 value halved (the sign bit is ignored, 0 and 0x7f read 0)
    and `s` the F32 tensor scale of the file's `<name>.scale` tensor (a scalar, one per row, or one per expert;
    required, as the reference refuses an NVFP4 tensor without one), multiplied in once at load. The activation scale `<name>.input_scale` cancels (no activation
    quantisation) and is not read. A nibble maps through `kvalues_mxfp4` as for MXFP4.
  - **Q1_0** (41, 18 B / 128: f16 `d`, `qs[16]`, element j = bit j mod 8 of byte j / 8), **Q2_0** (42, 18 B / 64:
    `d`, `qs[16]`, element j = bits 2(j mod 4) of byte j / 4), **PTQ1_0** (143, 28 B / 128: `qs[24]`, `qh[2]`, `d`;
    base-3 digits `((b * 3^n mod 256) * 3) >> 8`, five per `qs` byte in a 16-byte stage then an 8-byte stage
    (element `16n + m` of byte m, then `80 + 8n + m`), four per `qh` byte (element `120 + 2n + h`)). Planes as TQ2_0
    (PER 16 two-bit codes `c`, 16-bit `d` per block; Q1_0's `c` is 2 for a set bit and 0 otherwise).
  - **IQ1_S** (19, 50 B: `d`, `qs[32]`, `qh[8]` u16), **IQ1_M** (29, 56 B: `qs[32]`, `qh[16]`, `scales[8]`, f16 `d`
    in the top nibbles of the four scale u16s), **TQ1_0** (34, 54 B: `qs[48]` five base-3 digits per byte,
    `qh[4]` four, `d`), **TQ2_0** (35, 66 B: `qs[64]` 2-bit in Q2_K order, `d`). Planes (PER 16, 16-bit `d`
    per 256): TQ codes `c` (TQ1_0's digits `((b * 3^n mod 256) * 3) >> 8` decoded exactly at repack); IQ1
    words `idx0 | idx1 << 11 | s << 22 | neg0 << 25 | neg1 << 26` per 16 weights (`iq1s_grid` as 2-bit codes).
- **Dequantisation (the spec), in f32 with `reference::ops`, then one store R in the output dtype:**
  - Q8_0: `w = R(mul(f16→f32(d), i8→f32(q)))`.
  - Q4_K: `d1 = mul(f16→f32(d), u→f32(sc))`, `m1 = mul(f16→f32(dmin), u→f32(m))`,
    `w = R(sub(mul(d1, u→f32(q)), m1))`.
  - Q6_K: `w = R(mul(mul(f16→f32(d), i8→f32(sc)), i→f32(q - 32)))` (`q - 32` in integers, in [-32, 31]),
    the C evaluation order of llama.cpp's `d * sc[is] * q1`.
  - Q5_K: as Q4_K with the 5-bit q: `d1 = mul(d, sc)`, `m1 = mul(dmin, m)`, `w = R(sub(mul(d1, u→f32(q)), m1))`
    (llama.cpp: `d1 * ((ql & 0xF) + (qh & u1 ? 16 : 0)) - m1`).
  - Q3_K: `dl = mul(f16→f32(d), i→f32(s - 32))`, `w = R(mul(dl, i→f32(q)))`, q in [-4, 3] as above
    (llama.cpp: `dl = d_all * (scales[is] - 32)`, `dl * ((q >> shift) & 3) - (hm & m ? 0 : 4))`).
  - Q2_K: `dl = mul(d, u→f32(sc & 0xF))`, `ml = mul(dmin, u→f32(sc >> 4))`, `w = R(sub(mul(dl, u→f32(q)), ml))`.
  - Q4_0: `w = R(mul(i→f32(q - 8), d))`; Q5_0: `w = R(mul(i→f32(q - 16), d))` (llama.cpp: `x0*d`).
  - Q4_1, Q5_1: `w = R(add(mul(u→f32(q), d), m))` (llama.cpp: `x0*d + m`; an add, and `m` is the f16 min itself).
  - IQ2_XXS, IQ2_XS, IQ2_S: `db = mul(mul(d, add(0.5, u→f32(sc))), 0.25)` (`sc` per 32 weights in `IQ2_XXS`, per 16 weights in `IQ2_XS` / `IQ2_S`),
    `w = R(mul(mul(db, u→f32(grid_byte)), neg ? -1.0 : 1.0))` (llama.cpp: `db = d * (0.5f + sc) * 0.25f`,
    `db * grid[j] * (signs & mask ? -1.f : 1.f)`).
  - IQ3_XXS: `db = mul(mul(d, add(0.5, u→f32(aux32 >> 28))), 0.5)`,
    `w = R(mul(mul(db, u→f32(grid8)), neg ? -1.0 : 1.0))` (llama.cpp: `db = d * (0.5f + (aux32 >> 28)) * 0.5f`,
    `db * grid[j] * (signs & mask ? -1.f : 1.f)`).
  - IQ3_S: `db = mul(d, u→f32(1 + 2 * sc))`, `w = R(mul(mul(db, u→f32(grid9)), neg ? -1.0 : 1.0))`
    (llama.cpp: `db = d * (1 + 2 * sc)`, `db * grid[j] * (signs & mask ? -1.f : 1.f)`).
  - IQ4_NL: `w = R(mul(d, i→f32(kvalues_iq4nl[n])))`. IQ4_XS: `dl = mul(d, i→f32(ls - 32))`,
    `w = R(mul(dl, i→f32(kvalues_iq4nl[n])))` (llama.cpp: `dl * kvalues_iq4nl[qs[j] & 0xf]`).
  - NVFP4: `w = R(mul(i→f32(kvalues_mxfp4[n]), scale))`, exact up to the product with the tensor scale (llama.cpp:
    `v * ue4m3(d)`, then the matmul result times the tensor scale). Q1_0, Q2_0, PTQ1_0: as TQ2_0 (`w = +-d` for Q1_0).
  - TQ1_0, TQ2_0: `w = R(mul(i→f32(c - 1), d))`. IQ1_S, IQ1_M: `w = R(mul(mul(d, u→f32(2s + 1)), add(g, ±0.125)))`
    (llama.cpp: `dl * (grid[j] + delta)`); all exact. Pinned to ggml 1.3.0's `dequantize_row_*` (FNV of the bits, also for NVFP4, Q1_0, Q2_0 and PTQ1_0).
  - MXFP4: `w = R(mul(2^(e - 128), i→f32(kvalues_mxfp4[n])))` (llama.cpp: `x0*d`). The product is exact
    except at the f32 limits: e < 2 is a subnormal scale read as zero (DAZ), e ≥ 252 can overflow to ±inf.
  - Every conversion is exact. **Every product is exact** in f32: d has ≤ 11 significant bits (subnormal f16
    widens to a normal f32 ≥ 2^-24), sc and m ≤ 6, q ≤ 8 (Q8_0) or 4 (Q4_K), so no product needs more than
    21 bits and none is tiny. Hence the only f32 rounding is Q4_K's `sub` (correctly rounded; its operands
    are multiples of 2^-24, so the result is never subnormal and FTZ never fires), and Q8_0 is exact in f32.
    It follows that fusing `d1*q - m1` into an fma, or associating `d*sc*q` differently, gives the same bits;
    those are equivalent forms, not mutants. Non-finite d or dmin propagate by IEEE rules (inf·0 = NaN,
    inf - inf = NaN; NaN stored canonical).
  - **Q6_K is exact in f32**: d ≤ 11 significant bits, the int8 scale ≤ 7 (|sc| ≤ 127, or 128 = one bit),
    `q - 32` ≤ 5 (|q - 32| ≤ 31, or 32 = one bit), so `d·sc` needs ≤ 18 bits and `d·sc·(q-32)` ≤ 23 < 24;
    every nonzero product is ≥ 2^-24 in magnitude (never tiny, FTZ never fires) and < 2^28 (no overflow).
    R is the only rounding. The other association `mul(d, mul(sc, q-32))` is therefore an equivalent form,
    including for non-finite d: inf times a zero `sc` or `q - 32` is NaN in either order, and the sign of a
    product of three factors does not depend on their grouping.
  - **Exactness of the other types** (same argument: count significant bits; d, dmin, m from f16 have ≤ 11
    and are multiples of 2^-24, so no nonzero product is below 2^-24 and FTZ never fires; none overflows f32):
    - Q5_K: `d·sc` ≤ 17 bits, `·q` (q ≤ 31) ≤ 22: exact; `dmin·m` exact. `sub` is the only f32 rounding
      (operands multiples of 2^-24, so never subnormal), as for Q4_K. `fma(d1, q, -m1)` is an equivalent form.
    - Q2_K: `d·sc` ≤ 15 bits, `·q` (q ≤ 3) ≤ 17: exact; `sub` the only rounding.
    - Q3_K: `s - 32` ≤ 5 bits (|·| ≤ 31, or 32 = one bit), q ≤ 2 bits (|q| ≤ 3, or 4 = one bit): ≤ 18 bits,
      **exact in f32**; R the only rounding. `mul(d, mul(s - 32, q))` is equivalent (also for non-finite d, as
      for Q6_K).
    - Q4_0, Q5_0: `q - 8` ≤ 3 bits, `q - 16` ≤ 4: **exact in f32**; R the only rounding.
    - Q4_1, Q5_1: `q·d` ≤ 15 / 16 bits, exact; the `add` is the only f32 rounding (operands multiples of 2^-24:
      never subnormal). A contracted `fma(q, d, m)` (clang contracts `x0*d + m` on arm64 by default) is
      therefore an equivalent form; `sub(mul(q, d), -m)` is identical too. Not equivalent: rounding `q·d`
      to f16 first, or adding `m` before scaling.
    - IQ2_XXS, IQ2_XS, IQ2_S: `0.5 + sc` = `(1 + 2·sc) · 0.5` ≤ 5 bits (`> 0`), `* 0.25` shifts exponent by `-2`, grid magnitudes `g` ∈ `{8, 25, 43}` (≤ 6 bits, `> 0`), so `db·g` needs ≤ 11 + 5 + 6 = 22 ≤ 24 significant bits, **exact in f32**; minimum nonzero `|db| ≥ 2^-27` and `|w| ≥ 2^-24` (both normal in f32, FTZ never fires), and `inf · 0` never occurs even for `d = ±inf`; R is the only rounding.
    - IQ3_XXS, IQ3_S: `0.5 + (aux32 >> 28)` = `(1 + 2·l_s) · 0.5` ≤ 5 bits (`> 0`), `1 + 2·sc` ≤ 5 bits (`> 0`),
      grid magnitudes `g` ∈ `{4..62}` (≤ 6 bits, `> 0`) or `{1..15}` (≤ 4 bits, `> 0`), so `db·g` needs ≤ 20 / 19
      significant bits, **exact in f32**; every nonzero value has `|w| ≥ 2^-24` (never subnormal), and because all
      scale multipliers and grid magnitudes are strictly positive, `inf · 0` never occurs even for `d = ±inf`; R is
      the only rounding.
    - IQ4_NL: table values ≤ 7 bits: ≤ 18, exact. IQ4_XS: 11 + 5 + 7 = 23 bits ≤ 24: **exact in f32**, R the
      only rounding; the other association is equivalent.
  - The output dtype R is chosen by the caller (f32, f16, bf16). For `gguf_matmul` it is x's dtype.
- **Matmul.** `gguf_matmul(x, W)` is defined by "Quantised matmul family" above: the f32 values of the
  formulas here (no R) in 256-element segment chains folded in order, then one store in x's dtype. The
  decode matrix-vector kernels (`rows <= QMV_MAX_ROWS`) and the tiled prefill kernel are schedules of the same definition. (Before
  v2 it was `matmul(x, dequantize(W, x.dtype).T)`.)
- **Storage (exact repack, done on the host when the weight is built).** Raw blocks are repacked into aligned
  planes; this moves bits only. Q8_0: `qs` U32 [N, K/4] (word w = bytes 4w..4w+3 of the row's quants, LE) and
  `d` F16 [N, K/32]. Q4_K, Q5_K, Q6_K and Q4_0 are
  **interleaved** (one `u32` array per row, bound as both `qs` and `meta`): for the K-quants, per 256-element
  super-block the header words, then the 32 quant words (Q4_K: 4 + 32 words = the file's 144 bytes verbatim,
  `d | dmin << 16`, `scales` as three LE words, and the 128 quant bytes in the file's own nibble order; Q5_K:
  12 + 32 = the file's 176 bytes, those 4 words then 8 words of fifth bits, element k at bit k mod 32 of word
  k/32, and 32 quant words in MLX order; Q6_K: 21 + 32 = 212 bytes against GGUF's 210, 6.625 bpw against
  6.5625: `d` zero-extended, `scales` as four LE words, 16 `qh` words with the high 2 bits of element k at bits
  `2(k mod 16)` of word k/16 in MLX 2-bit order, and 32 quant words in MLX order); for Q4_0, pair-interleaved
  with 9 words per two 32-element blocks (one word holding both f16 `d`, block `2p` in the low half, then the 4
  MLX-order quant words of block `2p` and of block `2p + 1`; an odd last block takes 5 words: `d`, then 4 quant
  words; 18 bytes per block, no padding). Layout,
  consumers and measurements: [QUANT_LAYOUT.md](../QUANT_LAYOUT.md). Same bits per weight as GGUF, 4-byte aligned
  word loads, and one nibble order for every repacked 4-bit kernel.
  The other types keep the same idea: a `qs` plane of low bits in MLX order (4-bit: element k in nibble k mod 8
  of word k/8, `per_word` 8; 2-bit: element k at bits 2(k mod 16) of word k/16, `per_word` 16) and one meta
  plane; single high bits are stored as element k at bit k mod 32 of a u32 word. Per block (32 weights) or
  super-block (256): IQ4_NL: meta F16 `d` (18 bytes, as GGUF). Q4_1: one word `d | m << 16` (20).
  Q5_0: `d` (zero-extended), then `qh` (24 bytes against GGUF's 22: 6.0 against 5.5 bpw). Q5_1: `d | m << 16`,
  `qh` (24). Q2_K: 2-bit `qs`; meta `d | dmin << 16` and `scales` as four LE words (84). Q3_K: 2-bit `qs`;
  meta `d` (zero-extended), `scales` as three LE words, 8 `hmask` words (112 against 110: 3.5 against 3.4375
  bpw). IQ2_XXS: `qs` as 16 words (`PER` 16,
  each packing two 8-bit grid indices in bits `0..15` and two 7-bit `s7` sign groups in bits `16..29`); meta `d`
  (zero-extended) and one LE word packing the eight 4-bit scales (72 against 66: 2.25 against 2.0625 bpw). IQ2_XS:
  `qs` as 16 verbatim LE words (`PER` 16, two `q16` groups per word); meta `d` (zero-extended) and 2 LE `scales`
  words (76 against 74: 2.375 against 2.3125 bpw). IQ2_S: `qs` as 16 words (`PER` 16, two `low8` index bytes in
  bits `0..15` and two `signs` bytes in bits `16..31`); meta `d` (zero-extended), 2 LE `qh` words, and 2 LE `scales`
  words (84 against 82: 2.625 against 2.5625 bpw). IQ3_XXS: `qs` as 16 LE words (`PER` 16,
  4 grid bytes per word); meta `d` (zero-extended) and 8 `aux32` words (100 against 98: 3.125 against 3.0625 bpw).
  IQ3_S: `qs` as 16 LE words (`PER` 16); meta `d` (zero-extended), `scales` as one LE word, 2 `qh` words, 8 `signs`
  words (112 against 110: 3.5 against 3.4375 bpw). IQ4_XS: `d | scales_h << 16`,
  `scales_l` as one LE word (136). Every quant word lies in one scale group, so each kernel loads one word and
  its group's parameters.
- **Agreement with llama.cpp (a bound, not a promise).** In f32, `dequantize_row_q8_0/q4_K/q6_K` round
  exactly as above (the products are exact, so its compiler's contraction choice cannot matter; its f16
  conversion is exact): bit-identical dequantised weights. Measured: 0 of 31,457,280 Q8_0 weights
  (Qwen3-Embedding-0.6B Q8_0, 14 tensors), 0 of 23,068,672 Q4_K weights and 0 of 163,697,664 Q6_K weights
  (its `llama-quantize` Q4_K_M copy; 10 and 5 tensors, `token_embd` included) differ from the F32 file that
  `llama-quantize ... F32` (Homebrew llama.cpp 1.1.1) writes. The other types, over every tensor of
  `llama-quantize --allow-requantize` copies of the same model (Q5_K_M, Q5_K_S, Q3_K_M, Q3_K_L, Q2_K,
  Q4_0, Q4_1, Q5_0, Q5_1, IQ4_NL, IQ4_XS; counts summed over the files): 0 of 1,022,361,600 Q5_K,
  704,643,072 Q3_K, 264,241,152 Q2_K, 440,401,920 each of Q4_0, Q4_1, Q5_0 and Q5_1, and 430,964,736
  each of IQ4_NL and IQ4_XS weights differ (and 0 of the Q4_K and Q6_K tensors those files also hold).
  llama.cpp's Metal
  dequantisers differ: Q4_K's high-nibble path computes `d / 16` in half precision (inexact for small or
  subnormal d) and its f16 paths round to half. Its Q6_K Metal dequantiser computes `d·sc·q - d·sc·32`
  (q unsigned): for finite d every term and the difference are exact, so its f32 values equal ours, but an
  infinite d gives inf - inf = NaN where ours gives ±inf. Its matmuls (`vec_dot_*` with int8-quantised activations on
  the CPU; on Metal, half-precision operands (activations and dequantised weights rounded to f16)
  with reassociated simdgroup sums, see docs/EVAL.md) are different computations, so logits agree only to a
  tolerance. llama.cpp's Metal dequantisers for the other types (`312cf03`), against our f32 values: Q4_0 and
  Q5_0 compute `d·q + md` with `md = -8·d` (`-16·d`) in **half** precision, which overflows to ±inf for
  |d| ≥ 8188 (Q4_0) or 4094 (Q5_0) where ours is finite, and Q4_0/Q4_1 scale the high nibble by `d / 16`
  in half, inexact for small or subnormal d (the Q4_K issue); otherwise equal. Q3_K computes
  `dl·q - (hb ? 0 : 4·dl)` and Q2_K folds a half power-of-two `coef` into `dl`: exact for finite d (equal
  values), but an infinite d gives NaN where ours gives ±inf. Q5_K (`d / 16` in f32, exact), Q5_1, IQ4_NL
  and IQ4_XS compute our values. Every f16 path then rounds to half. Measured on that Q4_K_M file: greedy 20-token continuations equal `llama-simple`'s for 2 of 3
  prompts; the third differs at its first token, a near-tie (our top two logits differ by 0.006 of 27.4),
  and there `llama-simple` on the F32 copy (the same weights, no half-precision rounding of the
  quantised path) gives our tokens.
  The other types' files (Q5_K_M, Q5_K_S, Q3_K_M, Q3_K_L, Q2_K, Q4_0, Q4_1, Q5_0, Q5_1, IQ4_NL, IQ4_XS),
  same model, 4 prompts each (3 raw ChatML, 1 plain; `generate --raw --add-special`): 43 of 44 greedy
  20-token continuations equal `llama-simple`'s byte for byte; the other (Q2_K, first prompt) diverges at
  its 8th token, and there `llama-simple` on that file's F32 copy gives exactly our continuation.
- Evidence: `rustmlx/tests/gguf_quant/`. GPU == CPU bits for dequantize, the matvec and the tiled matmul, in f32,
  f16 and bf16, on random blocks and adversarial ones (subnormal, ±0, ±inf and NaN `d`/`dmin`; q = -128 and
  127; 6-bit scale/min extremes 0 and 63 in every sub-block slot; Q6_K scales -128, 127, 0, -1 and q = 0,
  63); the reference against an independent
  decoder of the raw bytes written in the test and against hand-worked blocks; `gguf_matmul` == the unfused
  graph; the x-gradient. Real tensors (ignored tests, `RUSTMLX_GGUF`, `RUSTMLX_GGUF_Q4K`, and optionally
  `RUSTMLX_GGUF_F32`/`RUSTMLX_GGUF_Q4K_F32` for the llama.cpp comparison): finite dequant, matvec and tiled matmul ==
  the unfused segmented graph bit for bit. Mutants caught: Q8_0 product rounded to f16 (kernel; and reference), q read
  unsigned; Q4_K `d·sc` rounded to half (kernel), min high bits from the wrong byte, `d·(sc·q - m1/d)`
  (reference); the matvec chain or a tiled K walk reordered. The equivalent form `fma(d1, q, -m1)` passes,
  as the exact products predict. Q6_K mutants caught: `d·sc` rounded to half and the scale read unsigned
  (kernel); llama.cpp Metal's `d·sc·q - d·sc·32` (kernel and reference; only infinite d tells it apart);
  the `qh` pairs of t and t^1 swapped and the `ql` nibble/offset roles swapped (reference repack, caught by
  the independent decoder). The other association `d·(sc·(q-32))` passes, as predicted. `tests/gguf/`:
  a D = 256 model mixing Q6_K, Q4_K and Q8_0 like a Q4_K_M file equals its dequantised dense twin.
- Evidence for the other types (same tests, every `GgufFormat`): GPU == CPU == the independent decoder (a
  literal transcription of each `dequantize_row_*` loop, f64) for dequantize, the matvec and the tiled
  matmul in f32, f16 and bf16, on random blocks and adversarial ones (every quant, scale and high-bit byte
  0x00 or 0xff, or a mix of 0x00/0xff/0x0f/0xf0, with the special `d`/`dmin`/`m` values above); a
  hand-worked block per type (Q4_1's with an add that rounds); the x-gradient; `tests/gguf/`: a D = 256
  Qwen3 and Llama model using all 12 types equals its dequantised dense twin on both streams; the
  ignored `real_mixed_files` (`RUSTMLX_GGUF_MIX`, quantised=F32 file pairs) for the counts above. Mutants
  caught (20; each by the decoder test, most also by the matmul and gradient tests): Q5_K high-bit word
  shift (kernel), fifth bit weighted 8 (reference), high bit of sub-block j^1 (repack); Q3_K hmask sign
  swapped and `s - 31` (kernel), `high2` shift by 2(i mod 4) (reference); Q2_K scale/min nibbles swapped
  (kernel), `dl·q + ml` (reference); Q4_0 `q - 7` (kernel), nibble halves swapped (repack); Q4_1 `q·d`
  rounded to half (kernel), `q·d - m` (reference); Q5_0 fifth-bit byte (kernel), `q - 15` (reference);
  Q5_1 `q·d - m` (kernel), `(q + m)·d` (reference); IQ4_NL table entry -128 (kernel), `kvalues[15 - q]`
  (reference); IQ4_XS `scales_h` shift (kernel), `ls - 31` (reference). Equivalent forms pass, as the
  exact products predict: Q3_K `d·((s-32)·q)`, Q2_K `fma(dl, q, -ml)`, Q4_1 `fma(q, d, m)`.

