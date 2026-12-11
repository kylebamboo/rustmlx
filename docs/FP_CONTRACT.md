# Floating-point contract

This document is the single source of truth: `reference::ops` implements it, and every kernel must match
the reference built on those primitives. Every rule below was **measured** on Apple M3 Ultra, macOS 27.2.1, by the tests named alongside it.
If any of those tests fail after an OS, Xcode or hardware change, the bit-exactness
guarantees are void until this document has been re-checked.

## Tiers

| Tier | Guarantee | Status |
|---|---|---|
| T0 | Same input, chip and OS → same bits on every run | required for every kernel |
| T1 | Same bits across Apple GPU generations and macOS updates | goal; verified by re-running the suite on each machine and OS |
| **T2** | GPU output == `reference` crate output, bit for bit | **the contract for every kernel** |

## Compilation (enforced by `CompileOptions::bit_exact()` + `msl/prelude.metal`)

- `MTLCompileOptions.mathMode = Safe`
- `MTLCompileOptions.mathFloatingPointFunctions = Precise`
- `languageVersion = 3.2` (pinned)
- `#pragma METAL fp math_mode(safe)`
- `#pragma METAL fp contract(off)` — **required**. Without it the compiler fused `x*z+x` into
  an FMA for 35% of the inputs (`fp_probe::contraction_is_off`).
- Shaders are compiled at runtime by the OS compiler (`newLibraryWithSource`); no Xcode toolchain is needed.

## f32 arithmetic semantics (`reference::ops`)

| Rule | Evidence |
|---|---|
| `+ - * / sqrt fma` are IEEE-754 round-to-nearest-even | `fp_probe::arithmetic_matches_reference_ops` (1M mixed inputs each) |
| **DAZ**: subnormal inputs read as a zero of the same sign | same |
| **FTZ, tininess detected *before* rounding**: if the exact result's magnitude is below 2^-126, the result is a signed zero, even when IEEE rounding would round it up to 2^-126 | `fp_probe::ftz_tininess_is_detected_before_rounding` (a model that rounds first and then flushes is wrong in 32 mul cases and 132 fma cases, the fma ones including cancellations `a*b + c` that land near 2^-126) |
| `sqrt` correctly rounded, all 2^32 inputs | `probe::exhaustive` (`fpcheck --full`) |
| `/` correctly rounded: all 2^32 f16-valued pairs, plus 16M random pairs near the overflow/underflow extremes | `probe::exhaustive` (`fpcheck --full`) |
| `rsqrt` correctly rounded, all 2^32 inputs (MSL does not promise this; it was measured) | `probe::exhaustive` (`fpcheck --full`) |

Consequence: a reference op may use **only** `reference::ops::{add, sub, mul, div, sqrt, rsqrt, fma, rint}`
plus exact operations (comparisons, bit manipulation, exact int↔float conversions). Raw f32 `+`/`*` in
reference code is a bug, because it keeps subnormals that the GPU flushes.

## NaN

Owned kernels are compared on exact bits, including NaN; hardware probes accept any NaN. Every kernel stores the canonical NaN: f32 `0x7fc00000`, f16 `0x7e00`, bf16 `0x7fc0`. NaN payload propagation
is hardware-defined, so it is never part of the contract.

## Transcendentals

Never use `metal::exp`, `precise::exp` and similar, or `f32::exp` and similar. Every transcendental is
owned: written in `reference/src/math.rs` and mirrored line for line in `kernels/src/msl/math.metal`.
- `exp_f32`: all 2^32 inputs are bit-identical between GPU and reference (`probe::exhaustive`,
  about 5 s); accuracy is ≤ 3 ULP across the normal output range.
- `log_f32`: the musl/fdlibm `logf` reduction and polynomial as an exact op sequence (separate
  roundings, no fma; see `reference/src/math.rs`). Subnormal inputs flush to ±0 (as GPU arithmetic
  does), so they give -inf; x < 0 gives NaN. All 2^32 inputs are bit-identical GPU vs reference
  (fpcheck --full; all f16 and bf16 inputs in the fast check). Accuracy is ≤ 1 ULP for every normal
  positive input (checked exhaustively).
- `sqrt`, `rsqrt` elementwise are the hardware instructions, correctly rounded under the FTZ model:
  measured over all 2^32 inputs. They are not owned code, so any chip or OS change shows up in fpcheck.
- `logsumexp(x)` = `m + log(sum(exp(x - m)))` and `log_softmax(x)` = `(x - m) - log(sum(exp(x - m)))`,
  graphs of the ops above, with `m = where(|max(x)| == inf, 0, max(x))`. `logsumexp` never computes
  inf - inf: an all -inf row gives -inf, and a row containing +inf gives +inf. `log_softmax` of an all
  -inf row is NaN, since it is -inf - (-inf) and the distribution is undefined. In a row containing +inf,
  that element is NaN and the others are -inf. Mask rows so that at least one entry is finite.
- Reducing over an empty axis list returns the input unchanged: no reduction runs, so nothing is
  flushed or canonicalised.

## Conversions

| Conversion | Rule |
|---|---|
| f16 → f32 | exact (hardware or reference) |
| f32 → f16 | hardware `half()` is exact RNE including f16 subnormal outputs; allowed (`fp_probe::hardware_conversions_match_measured_models`) |
| bf16 → f32 | bit shift |
| f32 → bf16 | **bit manipulation only** (`rx_f32_to_bf16`): RNE on the bits, **keeping** subnormal bits exactly as the CPU does. Hardware `bfloat()` zeroes subnormal inputs first and is not used by kernels |

## Dtypes (f32, f16, bf16): "widen, compute, round"

Every op loads its inputs **exactly** into f32 and computes in f32 with the `reference::ops` semantics
above (DAZ, FTZ, correctly rounded). It stores the result in the output dtype with round-to-nearest-even
and a canonical NaN (`reference::dtype::Dtype::{load, store}` ↔ `dtype.metal`).

- For `+ - * / sqrt` this gives the correctly rounded f16/bf16 result. f32 has p = 24 ≥ 2p + 2 bits for
  f16 (p = 11) and bf16 (p = 8), so double rounding is harmless. The one exception is the f32 flush:
  bf16 values below 2^-126 are flushed, not rounded to bf16 subnormals.
- Reductions accumulate in f32 through the fixed tree and round once, at the end.
- Casts are load then store: exact widening, RNE narrowing, no arithmetic (so no DAZ). Raw subnormal
  bits survive f32↔bf16, as on the CPU.
- Binary ops require equal dtypes. There is no implicit promotion; use `astype`.
- Evidence: `rustmlx/tests/dtypes.rs`. It tests every f16 and bf16 value for widen, round-trip,
  cross-casts and `exp`, plus tie-point and random f32→f16/bf16 narrowing, broadcast `+ - * /` over
  random bit patterns, and `sum`, all on both streams against an oracle built from `reference::fp`.

## Reductions

- The tree shape is part of the op's specification (see `reference/src/reduce.rs`). Fixed 256-thread threadgroups,
  32-lane xor butterflies, no atomics, no dependence on device-reported sizes.
- The pipeline cache rejects any device whose `threadExecutionWidth` is not 32.
- One tree serves every op (`reference::reduce::tree`, `rx_tg_*`): sum, mean, max and argmax, plus the
  sums inside softmax and the norms.
- **mean** = tree-sum / n. The division is a single rounding, and n is converted to f32 with RNE on the host.
- **max / argmax are selections.** Values are flushed *by bit manipulation* before any comparison, so the
  result never depends on whether the hardware flushes compare operands. NaN propagates (max returns the
  canonical NaN; argmax returns the first NaN's index). Ties, including +0 vs -0, go to +0 (max) or to
  the lowest index (argmax). Both combines are commutative and associative. Empty rows: max = -inf, mean =
  NaN, and argmax is rejected. argmax returns `u32` indices.

## Softmax and norms (`reference::norm` ↔ `norm.metal`)

All of these work on the last axis, one threadgroup per row, with every product and sum written out as a
separate primitive (contraction is off):

- **softmax:** m = max (as above), e_i = exp_f32(x_i - m), s = tree-sum(e), y_i = e_i / s. The kernel
  recomputes e_i in the final pass instead of storing it; same inputs and same ops give the same bits. A row
  whose max is ±inf or NaN becomes NaN.
- **RMSNorm:** r = rsqrt(tree-sum(x_i * x_i) / n + eps); y_i = (x_i * r) * w_i.
- **LayerNorm (two-pass):** mu = tree-sum(x) / n; var = tree-sum((x_i - mu)^2) / n;
  y_i = ((x_i - mu) * rsqrt(var + eps)) * w_i + b_i.
- Evidence: `rustmlx/tests/norms.rs`, which runs every op in f32, f16 and bf16 over row lengths around the
  256/32 tree boundaries, with NaN, ±0, subnormals, ±inf and ties. A mutation check (reordering one
  multiply in GPU RMSNorm) makes the GPU and CPU streams differ, so the test does detect order changes.

## Matmul (`reference::linalg` ↔ `matmul.metal`)

- C[i, j] = one FMA chain in k order: `acc = +0; for k in 0..K { acc = fma(A[i,k], B[k,j], acc) }` with
  `ops::fma` semantics, then a single store in the output dtype. K = 0 gives +0.
- The kernel stages tiles of exactly widened values through threadgroup memory: 64×64 output tiles with
  16-wide k tiles by default; each thread owns 8×4 outputs; vector loads when aligned. Each thread walks k
  strictly in order across tiles, and in a partial tile it stops at K rather than running `fma` against
  padding (0 × inf would give NaN). So tiling never changes bits.
- Operands may be strided or transposed views (`x.matmul(&w.t())` reads `w` in place). Broadcast batch
  dims are used in place when they collapse to one stride, and copied otherwise.
- Split-K and `simdgroup_matrix` are not part of T2.
- Evidence: `rustmlx/tests/matmul.rs`, run on shapes across tile edges in every dtype, with transposed
  weights, broadcast and non-collapsible batches, and K = 0, using inputs with heavy cancellation. A
  mutation check (k walked backwards inside a tile) makes the GPU and CPU streams differ.

## RoPE (`reference::rope` ↔ `rope.metal`)

- **Tables are input data, computed on the host:** `inv_freq_i = exp(-(2i/dims) · ln(base))`,
  `angle = (pos · scale) · inv_freq_i`, then cos/sin rounded to f32 (RNE) and flushed. Everything is
  computed with owned f64 `exp`/`ln`/`sin_cos` written with IEEE `+ - * /` only (no libm, no fma). The
  range reduction uses the fdlibm 4-piece π/2 split, valid to |angle| ≤ 1.6e6. So the tables are
  bit-identical on every IEEE-754 platform and OS. Accuracy: exp/ln ≤ 1e-14 relative, sin/cos ≤ 1e-12
  absolute, and f32 tables within 1 ULP of libm (fewer than 64 of 524k entries differ).
- **Rotation (GPU-mirrored):** `y1 = x1·c − x2·s`, `y2 = x2·c + x1·s`, each product rounded
  separately. Pairs are `(i, i+dims/2)` (split-half) or `(2i, 2i+1)` (traditional). Features at index
  ≥ dims pass through (load, then store).

## bf16/f16 model path

Weights stay in their stored dtype (bf16/f16) in memory and are widened exactly to f32 on load. Every product
and sum accumulates in f32 (matmul FMA chains, reduction trees). Each op's output is rounded to its dtype with
RNE (bf16 via bit manipulation) **at exactly the points where the unfused graph stores a tensor**, and nowhere
else. A fused kernel must reproduce those intermediate roundings; that is what makes "fusion never changes
bits" a testable claim.

## Attention (`reference::attention` ↔ `attention.metal`)

Fused attention is *defined* as the unfused graph `softmax((q @ kᵀ) * scale + mask) @ v`, op for op,
including every intermediate rounding R = store-then-load in the dtype:

- `s_j = R(dot_chain_d(q, k_j))`, then `s_j = R(s_j * R(scale))`, then (masked modes) `s_j = R(s_j + mask_j)`
  with `mask_j ∈ {+0, -inf}`.
- `p = R(softmax_row(s))`: fixed-tree max with bit-flush, exp, fixed-tree sum, divide.
- `o_d = dot_chain_j(p_j, v_jd)` in key order, stored once.
- Visibility: key j is visible to query i iff `j <= offset + i` and, with window w > 0, `(offset + i) - j < w`.
  A fully masked row is NaN (as softmax of an all -inf row). Tk = 0 gives +0.
- Kernels (any schedule must give exactly the bits above):
  - Decode (few query rows): three stages, scores, then the softmax tree, then P @ V with each output one chain
    in key order.
  - Prefill: query rows in chunks, also in three stages: scores via the tiled matmul (then the scale and mask
    roundings), the unchanged softmax tree, and P @ V via the tiled matmul.
  - Causal skip: when a GPU-side check proves Q, K and V finite and no dot product can overflow, every masked
    score is exactly -inf. Fully masked tiles are then not computed, softmax stops at the query's position, and
    P @ V chains stop at the last visible key. Each skipped term changes nothing exactly, except that a chain
    ending at -0 becomes +0 when a skipped value has a clear sign bit, as the full chain would; the kernel applies
    that correction. When the check fails, nothing is skipped.
  - The single-pass fused kernel remains only for Tk = 0.
  - GQA maps query head h to kv head `h / (H / Hkv)`.
- Evidence: `rustmlx/tests/attention.rs`. Fused == unfused graph == CPU stream in f32/f16/bf16, for no mask,
  causal, KV-cache offsets, sliding windows, GQA/MQA, Tk crossing 256-key blocks, D up to 256, fully masked
  rows and inputs at odd offsets. Dropping the rounding of p is detected.

## Quantised matmul (`reference::quant` ↔ `quant.metal`)

- **Format (MLX-compatible):** W [N, K] is quantised along K in groups of 32/64/128 at 4 or 8 bits, packed
  little-endian into u32 words (value j of a word at bits `[j·bits, (j+1)·bits)`), giving `wq` [N, K·bits/32].
  `scales` and `biases` are [N, K/group] in the model dtype.
- **Dequantisation:** `w[n,k] = R(fma(scale, q, bias))`, a single FMA rounded to the dtype as a stored
  dequantised weight would be. `q` converts to f32 exactly.
- `quantized_matmul(x, w)` is *defined* as `matmul(x, dequantize(w).T)`. The fused kernel is the tiled matmul
  with B tiles dequantised on the fly, so it equals the unfused graph bit for bit. This gives MLX *format*
  compatibility, not MLX bit compatibility.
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
read at commit `312cf03` (2026-12). **Our reference defines the bits**; agreement with llama.cpp is a reported
bound.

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
- **Dequantisation (the spec), in f32 with `reference::ops`, then one store R in the output dtype:**
  - Q8_0: `w = R(mul(f16→f32(d), i8→f32(q)))`.
  - Q4_K: `d1 = mul(f16→f32(d), u→f32(sc))`, `m1 = mul(f16→f32(dmin), u→f32(m))`,
    `w = R(sub(mul(d1, u→f32(q)), m1))`.
  - Q6_K: `w = R(mul(mul(f16→f32(d), i8→f32(sc)), i→f32(q - 32)))` (`q - 32` in integers, in [-32, 31]),
    the C evaluation order of llama.cpp's `d * sc[is] * q1`.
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
  - The output dtype R is chosen by the caller (f32, f16, bf16). For `gguf_matmul` it is x's dtype.
- **Matmul.** `gguf_matmul(x, W)` is *defined* as `matmul(x, dequantize(W, x.dtype).T)`: each output is one
  FMA chain in k order from +0 over `load(R(w))`, then one store. The decode kernel (rows ≤ 4) and the tiled
  prefill kernel are two schedules of the same chains; neither splits K.
- **Storage (exact repack, done on the host when the weight is built).** Raw blocks are repacked into aligned
  planes; this moves bits only. Q8_0: `qs` U32 [N, K/4] (word w = bytes 4w..4w+3 of the row's quants, LE) and
  `d` F16 [N, K/32]. Q4_K: `qs` U32 [N, K/8] (element k in nibble k mod 8 of word k/8, the MLX order) and
  `hdr` U32 [N, 4·K/256] (each super-block's first 16 bytes verbatim: `d | dmin << 16`, then `scales` as three
  LE words). Same bits per weight as GGUF (8.5 and 4.5), 4-byte aligned word loads, and one nibble order for
  every 4-bit kernel. Q6_K: `ql` U32 [N, K/8] (the low 4 bits of element k in nibble k mod 8 of word k/8, the
  Q4_K order) and `meta` U32 [N, 21·K/256]: per super-block one word `d` (zero-extended), `scales` as four LE
  words, then 16 `qh` words with the high 2 bits of element k at bits `2(k mod 16)` of word k/16 (the MLX
  2-bit order). 212 bytes per 256 weights against GGUF's 210 (6.625 bpw against 6.5625).
- **Agreement with llama.cpp (a bound, not a promise).** In f32, `dequantize_row_q8_0/q4_K/q6_K` round
  exactly as above (the products are exact, so its compiler's contraction choice cannot matter; its f16
  conversion is exact): bit-identical dequantised weights. Measured: 0 of 31,457,280 Q8_0 weights
  (Qwen3-Embedding-0.6B Q8_0, 14 tensors), 0 of 23,068,672 Q4_K weights and 0 of 163,697,664 Q6_K weights
  (its `llama-quantize` Q4_K_M copy; 10 and 5 tensors, `token_embd` included) differ from the F32 file that
  `llama-quantize ... F32` (Homebrew llama.cpp 1.1.1) writes. llama.cpp's Metal
  dequantisers differ: Q4_K's high-nibble path computes `d / 16` in half precision (inexact for small or
  subnormal d) and its f16 paths round to half. Its Q6_K Metal dequantiser computes `d·sc·q - d·sc·32`
  (q unsigned): for finite d every term and the difference are exact, so its f32 values equal ours, but an
  infinite d gives inf - inf = NaN where ours gives ±inf. Its matmuls (`vec_dot_*` with int8-quantised activations on
  the CPU, reassociated simdgroup sums on Metal) are different computations, so logits agree only to a
  tolerance. Measured on that Q4_K_M file: greedy 20-token continuations equal `llama-simple`'s for 2 of 3
  prompts; the third differs at its first token, a near-tie (our top two logits differ by 0.006 of 27.4),
  and there `llama-simple` on the F32 copy (the same weights, unquantised activations) gives our tokens.
- Evidence: `rustmlx/tests/gguf_quant.rs`. GPU == CPU bits for dequantize, the matvec and the tiled matmul, in f32,
  f16 and bf16, on random blocks and adversarial ones (subnormal, ±0, ±inf and NaN `d`/`dmin`; q = -128 and
  127; 6-bit scale/min extremes 0 and 63 in every sub-block slot; Q6_K scales -128, 127, 0, -1 and q = 0,
  63); the reference against an independent
  decoder of the raw bytes written in the test and against hand-worked blocks; `gguf_matmul` == the unfused
  graph; the x-gradient. Real tensors (ignored tests, `RUSTMLX_GGUF`, `RUSTMLX_GGUF_Q4K`, and optionally
  `RUSTMLX_GGUF_F32`/`RUSTMLX_GGUF_Q4K_F32` for the llama.cpp comparison): finite dequant, matvec == dequantised
  dense matmul bit for bit. Mutants caught: Q8_0 product rounded to f16 (kernel; and reference), q read
  unsigned; Q4_K `d·sc` rounded to half (kernel), min high bits from the wrong byte, `d·(sc·q - m1/d)`
  (reference); the matvec chain or a tiled K walk reordered. The equivalent form `fma(d1, q, -m1)` passes,
  as the exact products predict. Q6_K mutants caught: `d·sc` rounded to half and the scale read unsigned
  (kernel); llama.cpp Metal's `d·sc·q - d·sc·32` (kernel and reference; only infinite d tells it apart);
  the `qh` pairs of t and t^1 swapped and the `ql` nibble/offset roles swapped (reference repack, caught by
  the independent decoder). The other association `d·(sc·(q-32))` passes, as predicted. `tests/gguf.rs`:
  a D = 256 model mixing Q6_K, Q4_K and Q8_0 like a Q4_K_M file equals its dequantised dense twin.

## Sign, selection and comparison ops
These are exact (no rounding), so their semantics are fixed bit for bit:
- **`neg`, `abs`.** Flip or clear the sign bit by bit manipulation, never `0 - x`. A subnormal stays
  subnormal (no arithmetic, so no DAZ). NaN becomes the canonical NaN. For f16/bf16 the result is
  exactly representable, so the store does not round.
- **`maximum(a, b)`, `minimum(a, b)`, `relu(x) = maximum(x, +0)`.** These use the reductions'
  combines on bit-flushed operands. NaN in either gives the canonical NaN. Ties, including +0 vs -0,
  go to +0 for max and -0 for min. A subnormal operand acts, and is returned, as its signed zero.
  `clamp(x, lo, hi) = minimum(maximum(x, lo), hi)`.
- **Comparisons** (`eq ne lt le gt ge`) compare bit-flushed operands with IEEE semantics: -0 == +0,
  NaN is unordered (only `ne` is true). The result is a `u32` 0/1 mask. Measured on the M3 Ultra: the
  hardware already flushes subnormal compare operands (fpcheck's informational "compare flushes subnormal
  operands"), so there the explicit flush is equivalent and no test can catch its removal. It is kept
  because the spec does not promise this, and it makes the result independent of the chip.
- **`where(cond, a, b)`.** `cond` is `u32` (non-zero means true). It is a bit move of `a` or `b`, like
  `copy`, so NaN payloads pass through. `a` and `b` share a dtype, and all three broadcast.
- **`take_along_last(x, idx)`** is `x[..., idx[...]]`, a bit move. An index past the last axis gives the
  dtype's canonical NaN, as `take_rows` does.
- **`scatter_add_rows(base, idx, src)`** (the VJP of `take_rows`). Every row touched by an in-range index
  is `base` plus its contributions in index order, accumulated in f32 with one rounding per add
  (`reference::ops::add`), then stored once. Untouched rows are a bit copy of `base`, and indices past
  the table are skipped. The GPU order is fixed without atomics: a pass computes each index's next
  occurrence, and one thread per (row, column) follows that chain.
- **`cross_entropy(logits, targets)`** is `-mean(take_along_last(log_softmax(logits), targets))` over all
  positions: a graph of the ops above.
- **Reductions over several axes** (`sum_axes`, `mean_axes`, `max_axes`) reduce the reduced axes as
  one flattened row, in row-major order of the original axes, with the single fixed tree. Kept axes
  stay in order. `sum_to_shape(target)` (the broadcast VJP) is `sum_axes` over every broadcast axis
  at once.

## Fusion (`EvalOptions { fuse }`, on by default)
- **Regions.** `eval` fuses connected elementwise regions (binary, unary, cast, copy, compare, where of one
  shape, joined by same-shape edges) into generated kernels, one dispatch per region.
- **Exact by construction.** Each member is computed as its own kernel would be: its operands are the
  stored bits of their producers (external loads, or a member's bits kept in a register), loaded with the
  producer's dtype, then one op and one store with the member's dtype. There is no reassociation, no
  contraction across ops, and no change to any reduction.
- **Only needed outputs are written.** A member's output is written if something outside the region
  consumes it in this eval, it is a root, or it is held outside the graph (its reference count exceeds
  what the graph accounts for: optimizer state, user handles). Other members are unobservable and are not
  materialised.
- **Fusion never makes an eval fail.** A region whose kernel fails to compile or violates the dispatch
  contract (remembered, not retried), whose key collides, or whose members were evaluated concurrently
  runs per node instead. Pipelines are held from planning to dispatch, so `clear_kernel_cache` is safe
  during evals.
- **Epilogues.** A region may contain one head: a matmul or a sum/mean/max row reduction. The head's
  kernel body runs unchanged (same accumulation order, same final rounding to its dtype). It hands each
  stored output, as bits at its row-major index, to an epilogue visitor that computes the elementwise
  members at that index exactly as above. The head's output is written only if needed outside the region.
- **Alias views.** A view that addresses element i exactly where its source does (both row-major
  contiguous at offset 0, same size) joins its source's region as a bit move. Any other view (transpose,
  broadcast, slice) stays a region boundary.
- **A head never reads a member of its own region** (its operands must exist before its kernel runs).
- **Plan cache.** Region plans are cached by a structural key: per node, its primitive, dtype, device,
  shape, strides, offset and keep flag; per input, its position or an external's identity and metadata.
  A hit reuses the plan, write masks, layouts and pipelines, and the full key is compared on every hit. It
  changes only host cost, never a kernel or a bit.
- **Regions never form across a non-fusible dependency:** every external input precedes the region's
  first member.
- **Evidence.** Fused == unfused bits (`eval_with` with fusion on vs off) on random graphs (broadcasting,
  casts, compares, where, strided copies, NaN/inf/subnormal/±0) in three dtypes. Every GPU == CPU test in
  the suite now runs fused. Mutants (no validity check, wrong load dtype, outputs not written) are caught.

## Autodiff (`rustmlx::grad`)
- **Gradients are graphs of contracted ops** (`vjp`, `value_and_grad`, `grad`), so they are bit-identical
  on both streams by construction, and differentiable again.
- **Batch-shared weights accumulate in one chain.** `x [B.., M, K] @ w [K, N]` with a row-major `x` runs
  as one `[B*M, K] @ [K, N]` matmul (forward bits unchanged: each output is the same K-order FMA chain).
  The weight's gradient is therefore `x_flat^T @ g_flat`: one FMA chain over all B*M rows in row order.
  This differs from the earlier per-batch matmuls + batch reduce by rounding, so weight gradients and
  trained parameters from before this rule do not match bit for bit.
- **Accumulation order is fixed.** A value used by several consumers gets the sum of their contributions
  in reverse topological order of the forward graph (a deterministic DFS from the outputs), then in input
  order. The same program gives the same gradient bits on every run and on either stream.
- **Rules:**
  - fused attention is differentiated through its defining graph;
  - SwiGLU has an explicit derivative in f32, rounded once to each input's dtype: with `x = f32(gate)`,
    `e = exp(x · -1)`, `d = 1 + e`, `s = 1 / d`: `d_up = g · (x / d)` and
    `d_gate = ((g · f32(up)) · s) · (1 + x · (1 − s))`. It is finite for every finite x. Differentiating
    the defining graph instead gives `0 · inf = NaN` once `exp(-x)` overflows (x below about -88),
    which happens in Qwen3-0.6B's last MLP; the old rule is caught by `tests/grad.rs`;
  - `maximum`/`minimum` send the gradient to the selected operand, with ties going to the first;
  - `max` reductions send it to every position equal to the max (flushed compare);
  - `abs` at 0 and `relu` at 0 use the `x < 0` and `x > 0` branches;
  - norm backward passes compute in f32 and round once to the input dtype;
  - u32 inputs, `compare`, `dequantize` and quantised weights have no gradient (`quantized_matmul`
    differentiates w.r.t. x only).
- **Stacked projections.** The x-gradient of a stacked layer (`Linear::fuse`, e.g. q/k/v) is one
  chain over all stacked outputs, `g_stack @ W_stack`, not the sum of per-part chains. So input
  gradients depend on whether a model's projections were stacked. That is decided at load time from
  the weights' kinds and dtypes alone (dense and MLX-quantised stack; GGUF does not), identically on
  both streams, so T2 holds; but a stacked and an unstacked model differ by rounding.
- **Gradient norm** (`optim::grad_norm(&[g_1, .., g_P])`): `s_p = tree-sum(f32(g_p) · f32(g_p))` over
  each tensor's elements in row-major order (one flattened row, the fixed tree), then
  `sqrt(tree-sum([s_1, .., s_P]))` in the given tensor order (for LoRA, the parameter order below).
  A graph of the ops above, so bit-identical on both streams.
- **Evidence.**
  - GPU == CPU gradient bits, and identical across runs, for every rule.
  - Hand-built formula graphs are matched bit for bit.
  - Every rule is checked against central finite differences. These are the only tolerance-based tests
    in the suite (T3).

## LoRA (`rustmlx::lora`)
LoRA is a graph of the ops above, so an adapted forward, its loss and its gradients are bit-identical
on both streams by construction. These definitions pin the graph.

- **Adapted layer.** A base linear layer (dense, MLX-quantised or GGUF; frozen) with input `x` and stored
  output `base` (activation dtype `dt`, bias included) gets an adapter `A` [r, in], `B` [out, r] (both
  f32) and a scale `s` (f32, > 0). Its output is
  `y = R_dt( sub( f32(base), mul( (f32(x) @ Aᵀ) @ neg(B)ᵀ, s ) ) )`:
  1. `x32 = f32(x)` (exact widening; shared by every adapter on the same input);
  2. `h = x32 @ Aᵀ` [.., r] and `u = h @ neg(B)ᵀ` [.., out]: matmuls (one FMA chain per output, k
     order; batch-shared, so over flattened rows); `neg` is the sign-bit flip;
  3. `d = mul(u, s)`;
  4. `y = R_dt(sub(f32(base), d))`: the only rounding to `dt`.
  Mathematically `y = base + s·(x Aᵀ) Bᵀ` (PEFT's `base + lora_B(lora_A(x)) * scaling`); `neg(B)` and
  `sub` only fix the signs of zeros so that the next identity holds. Relation to PEFT's order
  (x cast to the adapter dtype, `(x Aᵀ) Bᵀ`, then `* s` after B, the sum in f32, one rounding to the
  base dtype): with the same chains, `v = h @ Bᵀ` and our `u` satisfy `u = −v` exactly except for the
  sign of a zero (RNE and FTZ are sign-symmetric; an exact-zero sum is +0 either way), so `u·s = −(v·s)`
  likewise and `sub(f32(base), u·s) = add(f32(base), v·s)` whenever that sum is nonzero. The two orders
  differ only in the sign of an output that is exactly zero (for B = 0, PEFT's turns `-0` into `+0`).
  PEFT's own matmuls (BLAS / Metal Performance Shaders) use other accumulation orders, so agreement
  with PEFT is a tolerance, not bits.
- **B = 0 identity (the reason for the form).** If every entry of B is ±0 and h is finite, then
  `y == base` bit for bit, so a freshly initialised adapter leaves every logit unchanged. Proof: each
  `u` chain is `acc = +0; acc = fma(h_k, ∓0, acc)`; `h_k·(±0)` is a zero and `+0 + (±0) = +0` (RNE), so
  `u = +0`; `d = +0 · s = +0` (s > 0); `sub(v, +0) = v + (-0) = v` for every v that is not
  f32-subnormal, including -0 (`-0 + -0 = -0`) and the canonical NaN. `f32(base)` is never subnormal:
  f32 results of the base ops are flushed (FTZ), a bf16 store of a normal f32 is normal, and f16
  subnormals widen to normal f32. The final `R_dt` of an exactly representable value is exact. The naive
  form `base + s·(h Bᵀ)` fails: it gives `+0` where `base` is `-0` (a matmul output is -0 when its
  chain flushes a tiny negative result). A non-finite h gives NaN (0·inf), as the base would.
- **Stacked projections.** `Linear::fuse` still stacks q/k/v and gate/up: the stacked base output is
  split into views (bits unchanged, as before), and each adapted part gets its own adapter on its slice.
- **Frozen base.** Only A and B are parameters. Gradients reach x through quantised layers by the
  x-only rules above; base weights are never updated.
- **Scale (host, f64, one rounding).** `s = f32(alpha / r)`, or with `use_rslora`
  `s = f32(alpha / sqrt(r))`. `alpha` and `r` are converted to f64 exactly (r < 2^53), `/` and
  `sqrt` are IEEE f64 (correctly rounded, so `f64::sqrt` is exact to the spec; no libm), and the f64
  result is rounded to f32 once (RNE). This is PEFT's `lora_alpha / r` or `lora_alpha / math.sqrt(r)`
  in Python floats, then used as an f32 multiplier. `s` must be finite and > 0 (alpha > 0).
  Per-module r and alpha follow PEFT's `rank_pattern` / `alpha_pattern`: the first key in JSON order
  for which `re.match(rf"(.*\.)?({key})$", path)` succeeds, with `path` the module path
  `model.layers.{i}.{self_attn|mlp}.{name}`. Keys are limited to `[A-Za-z0-9_.]` (with `.` matching
  any character, as in the regex) and an optional leading `^`; other regex syntax is refused.
- **Initialisation.** `B = +0` everywhere. `A = mul(sub(mul(u, 2), 1), bound)` with
  `u = random::uniform(key, [r, in])`, `key = Key::new(seed).fold_in(layer).fold_in(m)`, and m the
  module's index in (q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj) = 0..6.
  `bound = f32(1 / sqrt(f64(in)))` (host f64, one rounding). `u = k·2^-24` with k odd, so `2u − 1 =
  (k − 2^23)·2^-23` is exact and never zero: A is uniform on 2^23 symmetric nonzero points of
  (−bound, bound), with one rounding (the product with `bound`). This is the distribution of PEFT's
  default (`kaiming_uniform_(a=√5)`, bound `1/√in`), not its bits.
- **Training loss.** `tokens` [T] and a target mask [T] (`mask[0]` false; at least one target).
  The forward runs over `tokens[..T-1]` without a KV cache (the same graph as a cached prefill; attention
  reads the keys directly). Let `t_1 < … < t_n` be the targets. Hidden rows `t_j − 1` are gathered
  (`take_rows`, a bit move; every later op is per row, so these rows equal the full forward's), then the
  final norm and output head give `logits` [n, V]. `nll_j = neg(take_along_last(log_softmax(f32(logits)),
  tokens[t_j]))`, and `loss = div(sum(nll), f32(n))`: the fixed-tree f32 sum over the n values in
  position order, then one division by n (n < 2^24, exact). Masked positions do not enter the graph.
- **Optimizer.** AdamW (above, f32) over the adapter parameters only, in a fixed order: layer, then
  module index m, then A before B. Each step also reports `grad_norm` of the adapter gradients in that
  order.
- **Gradients at B = 0.** With every B entry ±0 and finite activations and cotangents, every dA entry
  is exactly +0: `dh = du @ neg(B)` is a chain of `fma(g, ±0, acc)` from +0, which stays +0 (as in the
  identity above), and `dA = dhᵀ @ x32` is a chain of `fma(+0, x, acc)` from +0, again +0. dB =
  `s`-scaled `(-du)ᵀ @ h` is generally nonzero, so the first AdamW step moves only B (and A only through
  weight decay); from the second step on dA is nonzero.
- **Padded batch.** B ≥ 1 sequences `tokens_b` [L_b] (L_b ≥ 1) with target masks [L_b] (`mask_b[0]`
  false), and a pad id `p` that is a valid token id (< vocab). Let `W = max_b L_b − 1` (W ≥ 1). Row b of
  the input is `tokens_b[..L_b − 1]` followed by `W − (L_b − 1)` copies of `p` (**right padding**). The
  forward (`LlamaModel::hidden_states_batch`) runs on the [B, W] ids with the unchanged causal mask
  (offset 0), RoPE positions 0..W and no KV cache; every linear layer sees the rows flattened to
  [B·W, in] (batch-shared weights, above). Pads are never targets; pad rows are computed, then ignored.
- **Batched == single (forward).** For every real position `t < L_b − 1`, the hidden row and logits row
  of sequence b equal those of its single-sequence forward over `tokens_b[..L_b − 1]` bit for bit, provided
  every pad row is finite and no pad key's score overflows (pads are valid tokens run through the same model,
  so this is the condition a sequence's own later tokens already meet). Proof, by induction over the layers
  (rows < L_b − 1 equal at the input to a layer ⇒ equal at its output):
  - embedding gather, RMSNorm (incl. q/k norms), SwiGLU, residual adds and casts act per row or per element;
    RoPE reads the table row of the position, which is the same position in both runs;
  - every linear layer (dense, MLX, GGUF) and every adapter matmul computes an output as one K-order FMA chain
    over its own input row and the weights: the number of rows, and the kernel chosen for it (matrix-vector or
    tiled), never change it (Matmul, Quantised matmul, GGUF sections);
  - attention, per (b, head, query i): keys j ≤ i are the single run's keys (same bits). Every other key, real
    or pad, is masked: `s_j = R(s + −inf) = −inf` (finite s). Right padding appends masked keys **after** the
    single run's keys (j ≥ L_b − 1). The max tree assigns element j to thread `j mod 256` with identity −inf,
    and `max_combine(a, −inf) = a`, so the max is unchanged. Each extra `e_j = exp(−inf − m) = +0`, and every
    partial sum of the e's is ≥ +0, so `acc + (+0) = acc` in each thread and a thread holding only extra
    entries holds +0, the identity: the sum, hence every visible `p_j`, is unchanged, and the extra `p_j` are
    +0. The P @ V chain is the single run's chain followed by terms `fma(+0, v_jd, acc)` (finite v): the exact
    sum is acc, so acc is kept when it is nonzero or +0. **Exception:** an acc of exactly −0 becomes +0 when
    `v_jd` has a clear sign bit. A chain of finite terms ends at −0 only when a negative partial result below
    2^-126 is flushed (FTZ) and every later term is zero; the next layer's chains absorb that sign (a
    `±0 · w` term leaves a nonzero or +0 acc unchanged) except in the same corner. So the identity holds
    except for the sign of a zero that only FTZ corners can produce. Removing it would need a per-row
    key-length mask in attention, which is not part of the op;
  - the final norm, output head and `log_softmax` act per row.
  Left padding breaks the identity (RoPE positions shift and real queries see the pads).
- **Batched loss.** Targets are listed in sequence order, then position order: `(b, t)` with `mask_b[t]`,
  t ≥ 1, read from flattened row `b·W + t − 1` with label `tokens_b[t]`. With `nll_j` as in the training
  loss, `nll_sum = sum(nll)`, the fixed-tree f32 sum over this concatenated list (one tree), and
  `loss = div(nll_sum, f32(n))` with n the total target count of the batch (1 ≤ n < 2^24, exact). It is the
  token-weighted mean, not the mean of per-sequence losses. With B = 1 there are no pads and the graph is the
  single-sequence training loss itself, so `step_batch` on a batch of one equals `step` bit for bit; in both,
  the 1/n reaches the gradients as the derivative of that one division (the backward seed `1 / n`, rounded
  once), not as a later scaling. An empty batch, an empty sequence, `mask_b[0]` set, a mask of the wrong
  length or n = 0 is an error.
- **Gradient through pad rows (no masking).** Pad rows (and real rows of sequences with no later target)
  receive a cotangent that is exactly a zero: `take_rows`' backward writes only target rows; each VJP of a
  per-row op is a sum of products each containing the row's cotangent; in attention the (real query, pad key)
  probabilities are +0, so `dS = p·(…)` and `dV = Pᵀ dO` give zeros for pad keys, and pad queries have zero dO.
  In each flattened weight-gradient chain (dA = dhᵀ x32, dB, and x-gradient chains over keys or queries), a
  pad row's term is `fma(x, ±0, acc)` with finite x: the exact result is acc, so acc is kept unless acc is −0
  and the product +0 (then +0). The same holds for a ±0 term added in a backward reduction tree (e.g.
  softmax's `Σ p·dP`), whose threads start from the identity +0. Hence the batched gradients equal the same chains with the pad rows deleted, except the sign of an
  entry that is exactly −0 at that point and gets only zero terms afterwards (again only via FTZ). Requirement:
  pad activations finite (`0 · inf` is NaN); real embeddings and the forward above keep them finite. Pad hidden
  rows are **not** masked to +0 before the projections: masking would not remove the zero-sign caveat
  (`+0 · g` still carries g's sign), the forward identity already needs finite pad rows, and leaving them
  unmasked keeps the training forward identical to inference. Consequence, tested: appending a sequence with
  no targets (which widens W and inserts pad rows mid-chain) leaves the loss and every adapter gradient bit for
  bit unchanged, and so does changing the pad id.
- **Gradient accumulation** over micro-batches `M_1, …, M_N` (in the caller's order), each a padded batch
  with `n_k` targets, `n = Σ n_k` (< 2^24): `S_k = nll_sum(M_k)` and `G_k = ∇ S_k` (the sum's gradient,
  seed 1, no division), each evaluated on its own. Accumulate in micro-batch order with f32 adds, starting
  from the first: `acc_1 = G_1`, `acc_k = add(acc_{k−1}, G_k)`, and likewise `S = S_1 + … + S_N`
  (sequential f32 adds). Then **once**, with `c = div(1, f32(n))` (an f32 division in the graph, so the
  same rounding on both streams): `g = mul(acc_N, c)` per element and the reported `loss = mul(S, c)`.
  Then `grad_norm(g)` (the norm of the accumulated, scaled gradient: the place where gradient clipping
  would go, never per micro-batch), and one AdamW step on g. Training computes in f32 throughout (adapters,
  gradients, optimizer); there is no reduced-precision compute path.
  - In real arithmetic this is the per-token mean over the whole window: the same value as one batch of all
    N micro-batches' sequences. **It is not bit-equal to it**, nor (even for N = 1) to `step_batch`, by
    rounding: one batch's weight gradients are one flattened chain over all rows, here a sum of
    per-micro-batch chains; its loss is one tree and a division, here per-micro-batch trees, adds and a
    multiply by a rounded reciprocal; its 1/n is the backward seed, here a final multiply.
  - **Guaranteed:** the result is a fixed graph of the micro-batch list (order, sequences, masks), so it is
    identical on GPU and CPU and on every run, independent of how evaluations are split (each micro-batch is
    evaluated separately to bound memory), and equal to the hand-built graph above bit for bit. Swapping
    micro-batches can change bits (f32 addition is commutative but not associative, so the order of three or
    more matters).
- **Evidence.** `rustmlx/tests/lora.rs`: B = 0 adapters on every module give the base logits bit for
  bit on GPU and CPU for dense bf16, MLX 4-bit and GGUF Q8_0/Q4_K/Q6_K models, and an adapted layer
  keeps a -0 base output; a 20-step fine-tune of a quantised model gives identical losses and adapter
  bits on GPU, CPU and a second run; adapter gradients equal a hand-written graph bit for bit and
  finite differences at T3 tolerance; the loss equals a host oracle built from `reference::reduce` and
  `reference::ops`; save/load round trips are bit-identical. Mutants caught: `base + s·(h Bᵀ)` (the -0
  test), a loss divided by T or including a prompt position, and a trainer that also updates a base
  weight. Batches and accumulation (same file): each sequence's logits in a right-padded batch (lengths
  1-40, pad ids 5 and 77) equal its single forward bit for bit on all six model kinds, GPU and CPU; the
  batch loss and NLL sum equal a host oracle from single forwards; appending an untargeted sequence or
  changing the pad id leaves the loss and every gradient bit unchanged; a batch of one equals `step` over
  10 steps; 10-step batched and accumulated fine-tunes are identical on GPU, CPU and a rerun; the
  accumulated gradient, loss, norm and update equal the hand-built graph. Mutants caught: a pad counted
  as a target, left padding, reversed micro-batch order, per-micro-batch means, a division by n instead
  of the multiply by `div(1, n)`, a partial accumulation kept after a failed `step_accum`. Not testable
  without fault injection: an optimizer advanced by an evaluation that fails (the trainer advances a copy
  and commits it only after the evaluation succeeds).

## Sampling (`reference::random`, `reference::sort` ↔ `random.metal`, `sort.metal`; `rustmlx::random`)
Sampling is integer arithmetic plus exact selections plus graphs of the ops above, so seeded sampling gives
the same tokens on both streams and on every run.

- **Philox-4x32-10** (Salmon, Moraes, Dror, Shaw, "Parallel random numbers: as easy as 1, 2, 3", SC'11;
  the Random123 library). Counter `c = (c0, c1, c2, c3)` and key `k = (k0, k1)` are u32 words. One round:
  `(hi0, lo0) = 0xD2511F53 · c0` and `(hi1, lo1) = 0xCD9E8D57 · c2` (full 64-bit products), then
  `c = (hi1 ^ c1 ^ k0, lo1, hi0 ^ c3 ^ k1, lo0)`. Between rounds the key is bumped (mod 2^32):
  `k0 += 0x9E3779B9`, `k1 += 0xBB67AE85`. Ten rounds, nine bumps. Integer-only, so it is exact on both
  streams. On the GPU the products are `ulong` multiplies, not `mulhi`.
- **Keys are explicit values** (`random::Key`). There is no global RNG state: every random op takes a key,
  and the caller derives new keys.
  - `Key::new(seed: u64)` = `(low 32 bits, high 32 bits)`.
  - `key.split(n)[i]` = words 0 and 1 of `philox(key, (i, 0, 0, 1))`.
  - `key.fold_in(d)` = words 0 and 1 of `philox(key, (d, 0, 0, 2))`.
  - Word 3 of the counter separates the domains: 0 for bits, 1 for split, 2 for fold_in.
- **`bits(key, shape)`** (u32): element `i` in row-major order is word `i mod 4` of
  `philox(key, (i div 4, 0, 0, 0))`. Element counts are below 2^32, so the block counter fits `c0`.
- **`uniform(key, shape)`** (f32, open interval): `u = (2·(b >> 9) + 1) · 2^-24` with `b` from `bits`.
  It keeps the top 23 bits of each word. The odd integer is below 2^24, so converting it is exact, and the
  product with 2^-24 is exact, never subnormal. Range: `{2^-24, 3·2^-24, …, 1 − 2^-24}`, 2^23 equally
  likely values, symmetric (`1 − u` has the same distribution), mean exactly 1/2. Neither 0 nor 1 occurs.
- **`gumbel(key, shape)`** = `neg(log(neg(log(u))))`, using the owned `log_f32` and the sign-bit `neg`.
  For every one of the 2^23 values of `u` the result is finite, in about [−2.8, 16.7]. This is checked
  exhaustively against the reference.
- **`categorical(logits, key)`** over the last axis = `argmax(f32(logits) + gumbel(key, shape(logits)))`
  (Gumbel-max), so every rule follows from `add` and `argmax`:
  - an exact tie of `x + g` goes to the lowest index;
  - `-inf` is never chosen unless the whole row is `-inf`, in which case the result is index 0;
  - `+inf` absorbs the noise, so the first `+inf` is chosen;
  - a row containing NaN returns its first NaN's index. That result is defined but not meaningful: NaN
    logits are a model bug.
  Why Gumbel-max rather than an inverse CDF: it is a graph of existing T2 ops with no new arithmetic
  kernel. It needs no normalisation (no exp, no sum, no division), so no rounding of probabilities or
  cumsum can shift a token boundary. It is elementwise plus one fixed-tree argmax. The cost is one 32-bit
  draw per vocabulary entry, which Philox makes cheap and parallel. `P(i) ∝ exp(x_i)` holds up to the
  2^23-point quantisation of `u`.
- **Sort order (`argsort`, `sort`).** These are stable ascending sorts of a float row (f32, f16 or bf16,
  widened exactly). They compare a u32 key `K(x)` computed by bit manipulation, and break ties by index,
  lower first:
  - subnormals are flushed to a zero of the same sign first;
  - both zeros map to `0x80000000`, so -0 and +0 tie;
  - any NaN maps to `0xFFFFFFFF`: NaN sorts after `+inf`, and all NaNs tie (index order);
  - otherwise a negative value maps to `!bits` and a non-negative one to `bits | 0x80000000`.
  Each position's sort key `(K(x) << 32) | index` is unique, so the sorted order is unique. Any correct
  sorting network gives these bits. The GPU uses a bitonic network padded to a power of two with `!0`:
  global steps for distances of at least 2048 keys, threadgroup-memory passes below that. Padding cannot
  collide, because rows are limited to 2^30 elements (and rows × padded length < 2^32). `argsort`
  returns u32 indices. `sort(x) = gather_last(x, argsort(x))` is a bit move. A descending order is
  `argsort(neg(x))`: largest first, ties still by lower index, NaN still last.
- **`argsort_ranks`** returns `(order, ranks)`, where `ranks[order[j]] = j` (the inverse permutation, a
  scatter of a permutation, so it cannot conflict).
- **`gather_last(x, idx)`**: `x [.., n]`, `idx` u32 `[.., m]` (same leading dims) → `[.., m]`, with
  `out[.., j] = x[.., idx[.., j]]` as a bit move. An index ≥ n gives the dtype's canonical NaN.
- **`cumsum(x, axis)`** is sequential: `acc = +0; for j in order: acc = ops::add(acc, x_j); y_j = R(acc)`.
  The accumulator stays f32 and is never re-rounded to the dtype, and each output is stored once. So the
  first output is `0 + x_0`, which flushes a subnormal x_0 and turns -0 into +0, exactly like `sum`. NaN
  and inf propagate by IEEE addition, and `+inf + -inf` = canonical NaN. The GPU runs one thread per row in
  the same order (no scan tree).
- **`sample(logits, {temperature T, top_k k, top_p p}, key)`** over the last axis is this graph, in this
  order:
  1. Validate: T is finite and ≥ 0, p is in [0, 1] (not NaN), k is any integer (0 means off).
     `x = f32(logits)`.
  2. If T = 0, return `argmax(x)` (greedy; the key is unused).
  3. `x = x / T` (`ops::div`). A tiny T overflows to ±inf; a huge T flushes to ±0, which is uniform.
  4. Filters are active when 1 ≤ k < V or p < 1. Then:
     - `(order, ranks) = argsort_ranks(neg(x))` (descending, lower index first, NaN last).
     - `xs = gather_last(x, order)` (the sorted logits).
     - **top-k**: `xs[j] = -inf` for `j ≥ k`. k = 0 or k ≥ V is off.
     - **top-p** (after top-k):
       - `q = softmax(xs)`, the fixed tree over the sorted row, as Hugging Face computes it;
       - `c = cumsum(q)`, sequential;
       - keep position j iff `e_j < p`, where `e_0 = -inf` and `e_j = c_{j-1}`: the mass strictly before j
         is below p, with no subtraction;
       - otherwise `xs[j] = -inf`.
       Position 0 is always kept, so p = 0 keeps exactly one token (the same as k = 1). p = 1 is off: it
       keeps every token, rather than dropping a tail whose rounded mass reaches 1. If softmax gives NaN
       (a row with NaN or +inf, or all -inf), every `e_j` with j ≥ 1 is NaN and fails `<`, so only
       position 0 is kept.
     - `x = gather_last(xs, ranks)`, which restores vocabulary order with the filtered entries at -inf.
  5. Return `categorical(x, key)`.

  The nucleus order is the order of the logits, not of the rounded probabilities: q is computed in that
  order, so one sort serves both filters. Its tie rule (lower index first) is the stated one. Sampling
  always happens in vocabulary order, so `sample` with every filter off equals `categorical(x / T)`.
- **Generation** (`LlamaModel::generate_sampled`): the token at step s is
  `sample(logits_s, params, key.fold_in(s))`. With T = 0 it equals `generate_greedy` token for token.
- **Not promised:** compatibility with MLX's or JAX's random streams. They use different key derivations
  and different bit-to-float maps.
- **Evidence** (`rustmlx/tests/sampling.rs`, `reference::random` tests, `tests/model.rs`):
  - the Random123 known-answer vectors for philox4x32 at 7 and 10 rounds;
  - GPU == CPU == independent oracle for `bits`, `uniform`, `argsort`, `argsort_ranks`, `sort`,
    `gather_last` and `cumsum`, in three dtypes, on rows around the power-of-two boundaries, with NaN
    payloads, ±inf, ±0, subnormals, ties and all-equal rows;
  - exhaustive finiteness of `gumbel`;
  - `sample` == a host oracle written from this section, on both streams, over temperature extremes,
    k ∈ {0, 1, 2, V−1, V, > V}, p ∈ {0, small, 0.9, 1} and adversarial logits;
  - the exit test: a seeded sampling loop on a synthetic model gives identical tokens on GPU and CPU and
    across runs.

## Mixture of experts (`reference::moe` ↔ `moe.metal`, `quant.metal`; `rustmlx::moe`)

Sources of the semantics, read 2026-12 on `main`: Hugging Face transformers
`models/qwen3_moe/modeling_qwen3_moe.py` (`Qwen3MoeTopKRouter.forward`, `Qwen3MoeExperts.forward`),
`models/qwen3_vl_moe/modeling_qwen3_vl_moe.py` (`Qwen3VLMoeTextTopKRouter.forward`),
`models/qwen2_moe/modeling_qwen2_moe.py` (`Qwen2MoeSparseMoeBlock.forward`); mlx-vlm
`mlx_vlm/models/qwen3_vl_moe/language.py` (`Qwen3VLMoESparseMoeBlock.__call__`). Where they differ we follow
HF and list the difference. **Our definition fixes the bits**; agreement with either is a semantic match, not a
bit match.

One MoE layer, input `h` [T, D] in the activation dtype dt, E experts, k selected (1 ≤ k ≤ E). Every step is a
graph of contracted ops, so the layer is GPU == CPU by construction, and its structure does not depend on the
routing values (routing is data: one gathered-matmul node per projection, never one node per expert).

1. **Router logits** `l = Linear(h)` [T, E] in dt: the router is an ordinary dense or quantised `Linear` (HF:
   `F.linear` in the model dtype; the MLX checkpoint stores it 4-bit).
2. **Probabilities** `p = softmax(astype(l, f32))`: exact widening, then the fixed-tree softmax (above) in f32.
   p stays f32. (HF: `softmax(..., dtype=torch.float)`. mlx-vlm: `softmax(precise=True)` returns dt, so its
   probabilities are rounded to bf16 before selection, which creates ties ours does not have.)
3. **Selection** `idx = top_k(p, k)`, U32 [T, k]: the k entries that come first in the order "larger value
   first; values flushed by bit manipulation (subnormal = signed zero, -0 == +0); ties go to the lower expert
   index; NaN after every number" (exactly the first k of `argsort(neg(p))`, the sampling sort order). The k
   indices are returned in **ascending expert id**: the result is the selected set, the rank order is not
   kept. Only comparisons, no arithmetic. NaN: softmax turns a row with a NaN or +inf logit (or with every logit
   -inf) into all-NaN, so such a row selects experts 0..k-1 with NaN weights, and that token's output is
   NaN. A -inf logit among finite ones just gets probability 0 (exp(-inf) = 0 after the max subtraction). Top-k is piecewise
   constant: **no gradient flows through the selection**. `idx` is one graph node that feeds the expert
   matmuls and the weights, and the backward pass uses that same node (never a recomputed selection).
   (HF: `torch.topk`, tie order unspecified; mlx-vlm: `argpartition`, order unspecified.)
4. **Weights** `w = gather_last(p, idx)` (f32 bit move). If `norm_topk_prob`: `s = tree-sum(w)` (the fixed
   reduction tree over the k values in ascending-expert-id order), `w_j = ops::div(w_j, s)`. Then
   `w = R_dt(w)`, one rounding. (HF: the same in f32, `/=` then `.to(dtype)`; its sum order is unspecified.
   Qwen3-VL-MoE's HF router always renormalises; its config sets `norm_topk_prob: true`.)
5. **Experts** are packed: one tensor per projection, gate and up [E, I, D], down [E, D, I], dense in dt or
   MLX-quantised along the last axis (`wq` [E, N, K·bits/32], `scales`/`biases` [E, N, K/group]; the
   "Quantised matmul" format per expert). `gather_matmul(x, idx, W)` with x [T, k, K] (slot j's input row):
   `y[t, j, :] = x[t, j, :] @ W[idx[t, j]]^T`, each output **one FMA chain over K in k order from +0** over the
   dequantised weights `R(fma(scale, q, bias))`, stored once in dt. That is `quantized_matmul(x[t, j], W_e)`
   (or `matmul(x[t, j], W_e^T)` for dense) row by row. An index ≥ E gives a row of the canonical NaN.
   The layer computes `g = gather_matmul(hb, idx, gate)`, `u = gather_matmul(hb, idx, up)` with `hb` = h
   broadcast over the k axis (a view), `a = swiglu(g, u)` (the dense MLP's definition), and
   `y = gather_matmul(a, idx, down)`, [T, k, D].
6. **Combine** `out[t, d] = R_dt(acc)` with `acc = +0; for j in 0..k: acc = fma(w[t, j], y[t, j, d], acc)`,
   j in **ascending expert id** (the order `idx` holds): `matmul(w [T, 1, k], y [T, k, D])`, one FMA chain per
   output, rounded once. Why ascending expert id: it is HF's accumulation order (`index_add_` per hit expert,
   experts ascending), and it depends only on the selected set, so the rank order of the probabilities
   (and how its ties break) cannot change the output. Why one chain: it is an existing T2 op with its VJP.
   HF rounds each product and each partial sum to dt; mlx-vlm rounds each product to dt, then sums over k.
   Ours differs from both by at most k + 1 dt roundings.
7. **Shared expert** (Qwen2-MoE; Qwen3-MoE has none): `se = Mlp(h)` (the dense MLP definition),
   `z = astype(Linear_sg(h), f32)` ([T, 1], `shared_expert_gate`), `sg = R_dt(div(1, add(1, exp(neg(z)))))`
   (separate f32 ops: sign-bit `neg`, owned `exp`, `add`, `div`), `sh = R_dt(sg * se)`, and the layer output
   is `R_dt(out + sh)`: added **exactly once, after** the routed combine. (HF:
   `expert_output + F.sigmoid(shared_expert_gate(x)) * shared_expert(x)`.)
8. The decoder block is the dense one with the MLP replaced: `x = x + moe(post_attention_norm(x))`.

- **Dense equivalence.** With E = 1, k = 1, no shared expert: `p = exp(0)/exp(0) = 1` for finite logits, the
  weight is 1 (renormalised or not), the gathered matmuls are the dense chains, and `fma(1, y, +0) = y` for
  every y except y = -0 (gives +0; y is a stored chain result, so never subnormal). So the layer equals the
  dense MLP bit for bit except that a -0 output becomes +0, which changes the residual sum only when the
  residual is also -0.
- **Autodiff.** Expert weights are frozen: `gather_matmul` differentiates w.r.t. x only (like
  `quantized_matmul`), `dx[t, j, :] = g[t, j, :] @ W_e` with W the dense (or dequantised) experts, each output
  one FMA chain over N in order from +0; the broadcast of h over the k axis sums the slot gradients with the
  fixed tree (`sum_to_shape`). The combine's gradient is the matmul VJP (to w and to y). `gather_last`
  differentiates as a per-slot scatter of the gradient into its row position, summed over slots with the fixed
  tree. So the router input (and a dense router's weight) gets gradient through w, renormalisation, the
  gather and softmax; nothing flows through `idx`.
- **Schedules** (bits as above in every case): decode (few rows) reuses `qmatvec`'s producer/consumer
  structure per (token, slot) row, reading only that row's expert. Prefill buckets the T·k rows by expert with
  a deterministic counting sort (one threadgroup, no atomics, rows in ascending order within an expert), then
  runs the tiled (dequantising) matmul per (expert, row tile), reading only selected experts. Quantised
  experts use 32-row tiles when the rows per expert average at most `GATHER_SMALL_ROWS_PER_EXPERT` (the
  common prefill case), else 64-row tiles; dense experts use 64-row tiles. Same bits either way. A dispatch
  binds a fixed set of buffers (x, idx, the packed weight planes, output, parameters, bucket scratch): the
  count does not depend on E.
- **Chip independence.** Routing uses only bit-flushed comparisons (top-k), the fixed softmax tree with the
  owned exp, and correctly rounded `+ - * / fma`: nothing chip-specific beyond what `fpcheck` already
  measures. `fpcheck` runs a top-k probe (GPU vs reference on tie-heavy and NaN rows), so a run on another
  chip checks it.
- **Evidence:** `rustmlx/tests/moe_ops.rs`, `moe_model.rs`, `moe_train.rs`, `moe_lora.rs` (`moe_real.rs`
  is ignored: the real checkpoint) and the `reference::moe` tests: top-k GPU == CPU == an independent
  oracle (ties, ±0, subnormals, NaN rows, all-equal rows, a tie storm); gathered matmul (dense and 4/8-bit,
  decode and prefill schedules, out-of-range indices) == per-row `quantized_matmul`/`matmul`; synthetic MoE
  models (dense and quantised experts, with and without a shared expert) GPU == CPU == a hand-written per-token
  forward; gradients == hand-built graphs and finite differences; the plan cache hits across routings;
  mutation checks listed there.

## KV cache modes (`reference::kvcache` ↔ `kvcache.metal`; `rustmlx::kvcache`)

The KV cache has a default mode and opt-in modes. **Every opt-in mode that drops or quantises cached keys is a
different model** from the default: its logits are not the default model's logits, and nothing here promises
they are close. Each mode is defined below exactly, so its bits are GPU == CPU (T2) under that mode. Quality
against the default is measured and reported (docs/inference.md, ROADMAP item 3), never assumed.

Notation: a forward call appends T tokens at positions `offset .. offset + T`; query row i has position
`p = offset + i`. K and V rows are the post-RoPE keys and the values of one KV head, D = head_dim. R = store
then load in the activation dtype dt. Positions are u32: `offset + T ≤ 2^32 - 1`.

**Modes.**

| Mode | Visible keys of query p | Storage per (token, KV head) | Default? |
|---|---|---|---|
| full | `0 ..= p` | D values in dt | yes |
| window W, sinks S | `{j ≤ p : j < S} ∪ {j ≤ p : p - j < W}` | D values in dt | no |
| quantised (bits, G) | as full or window | one packed row (below) | no |

`window` W ≥ 1; `sinks` S ≥ 0 (S > 0 needs a window). Quantisation combines with either.

**Positions and RoPE.** A key is rotated once, at write, with its own absolute position, and is never
re-rotated: a key keeps its original RoPE position however far the window has moved. This is the classic
sliding-window semantics. StreamingLLM's variant, which re-positions the cached keys relative to the window
(rotating at read time, so sinks sit at positions 0..S-1 and window keys right after), is a different model
and is **not** implemented.

**Visible set and logical order (window mode).** `V(p) = {j ≤ p : j < S} ∪ {j ≤ p : p - j < W}`. A position
that is both a sink and in the window is counted once. So:
- `|V(p)| ≤ S + W`; while `p < S + W`, `V(p) = {0 ..= p}`, exactly the full model's visible set;
- with `s_vis = min(S, p + 1)` and `w0 = max(S, p + 1 - W)` (taking `p + 1 - W` as 0 when W > p + 1),
  `V(p) = [0, s_vis) ∪ [w0, p]`, the second range empty when `w0 > p`;
- the **logical key order** is ascending position, which is "sinks first, then window keys in position order"
  (every sink position is below every non-sink window position).

**Window-mode attention (the definition).** For query p, with the "Attention" definitions of a score and a
probability:
- `s_j = R(R(R(dot_chain_d(q, k_j)) * R(scale)) + 0)` for `j ∈ V(p)`: the masked-mode score sequence, with
  the `+0` of a visible mask entry (so a score of -0 becomes +0, as in the full model).
- `m` = max over V(p) (flushed selection, as softmax). `sum` = the fixed reduction tree with **key position j in
  tree slot j**: thread `j mod 256` adds the terms `exp_f32(s_j - m)` of its positions in ascending j, then the
  butterflies. This is the tree the full model's masked softmax builds over positions `0 ..= p`, where every
  invisible key adds `exp(-inf - m) = +0` to a non-negative partial (an exact identity); those terms are
  therefore skipped, not computed.
- `p_j = R(div(exp_f32(s_j - m), sum))` for `j ∈ V(p)`.
- `o_d = dot_chain` over `j ∈ V(p)` **in logical order**, from +0, stored once. Invisible keys take no step
  (their values may have been evicted).

Relation to the full model's masked `attention` (the existing `AttnMask` window mode) over the same keys:
- **Decode rows with S = 0 are identical**: for query p over keys `0 ..= p` with `Causal { offset: p, window: W }`,
  the masked full computation has the same scores, max, tree partials (invisible terms are exact +0
  additions), probabilities, and its P·V chain has extra *leading* steps `fma(+0, v_j, +0) = +0`, provided the
  evicted v_j are finite. So the window cache equals the full cache plus a window mask, bit for bit.
- With sinks, the full model's chain would have steps for the keys between the sinks and the window:
  `fma(+0, v, acc)` is `acc` unless `acc = -0` (an FTZ underflow) and v has a clear sign bit, when it is +0.
  Multi-row (prefill) rows of the full model also take *trailing* steps for keys after p (the causal-skip
  correction exists for exactly this). In both cases the only possible difference is the sign of an exactly
  zero output element reached through FTZ.
- Hence with `W ≥ offset + T` and S = 0 the window mode equals the full mode: decode rows bit for bit, prefill
  rows up to that zero-sign corner.

**Physical layout (window mode).** Per layer, K and V are buffers of `S + R` rows, `R = W + C`, C = the most tokens
one forward call writes (`prefill_chunk`, default 512 in window mode). Position j is stored at row j if j < S,
else at row `S + (j - S) mod R`. The buffer grows by doubling from 256 rows up to `S + R`; below that the map is
the identity. (Full mode grows the same way: doubling from 256 rows up to 32768, then by 32768 rows.) A call appending positions `P0 .. P0 + T - 1` (T ≤ C) overwrites positions `j - R`, all below
`P0 - W + 1`, the oldest key its first query still sees, because `R ≥ W + T - 1`. So memory is bounded by
`S + W + C` rows per layer for any context length, and evicted rows are reused. The kernels read keys through
this map in logical order (sinks, then the window keys as at most two contiguous ring runs); the map moves bits
only, so the physical layout never changes a result. Forward calls longer than C are split into chunks of C.

**Schedules (window mode; any schedule must give the bits above).**
- Single query row (decode): three stages as the "Attention" decode schedule, reading keys through the map:
  scores per (key, row), the softmax with position tree slots, P·V chains over the visible keys as at most
  three contiguous storage runs (sinks, ring up to its end, ring from its start).
- Several query rows (prefill chunks): the call's key range (the sinks, then the first row's window start to
  the last position) is gathered dense (bit copies; dequantised for a quantised cache, which is its
  definition). The dot products are one `matmul` (each output is exactly `R(dot_chain_d)`); a softmax kernel
  applies the score roundings, the max, the position-slot tree and the division per row over that row's
  visible columns and writes +0 at every other column; P·V is one `matmul` over all gathered columns. Its
  extra steps `fma(+0, v, acc)` for a row's invisible columns are identities except that they turn an
  accumulator of -0 into +0 (v with a clear sign bit) and that `0 · inf` is NaN; so a matmul output can
  differ from the definition only when it is a zero or a NaN, and exactly those elements are recomputed as
  the chain over the visible columns (`kv_pv_fix`).

**Quantised cache.** On write, each (token, KV head) row of D values is quantised in groups of G values
(G divides D; G = 64 is the default and the CLI's, 32 is allowed) with `bits = 8` (4 is an experiment, not a
supported mode). Per group, exactly `reference::quant::quantize`:
- values flushed; `lo` = min, `hi` = max as selections in the order `-0 < +0` (no arithmetic);
- `range = sub(hi, lo)`; `scale = range > 0 ? div(range, 2^bits - 1) : 1`; `s = R(scale)`, `b = R(lo)`;
- `q = clamp(rint(div(sub(v, b), s)), 0, 2^bits - 1)`, a NaN quotient giving 0;
- non-finite: if the group holds a NaN or ±inf, or `range`, `s` or `b` is not finite, then `s = b =` the canonical
  NaN of dt and every `q = 0`, so the group dequantises to NaN (the host `quantize` rejects such input instead).

Packed row (U32 words): `D·bits/32` value words (value k of a word at bits `[k·bits, (k+1)·bits)`, MLX's
packing), then per group the parameters: for f16/bf16 one word `s_bits | b_bits << 16`, for f32 two words `s`,
`b`. For D = 128, G = 64, 8-bit, bf16: 34 words = 136 bytes instead of 256.

Dequantised value `x̂ = R(fma(s, q, b))` (the "Quantised matmul" dequantisation). **Attention is defined over
the dequantised cache**: every attention row is the row the unquantised mode computes with every cached K and V
row, the current call's own rows included, replaced by its dequantised copy. Kernels read the packed rows and
dequantise in registers; the result is the same bits. In full mode, single-query calls run the KV-cache kernels
(for one query at the last position they compute exactly `attention`'s decode row: no trailing keys), and
multi-row calls dequantise rows `0 .. offset + T` to a dense temporary and run `attention` unchanged.

**Chunked prefill (any mode).** A prompt fed as several forward calls ("chunks") gives, row for row, the
logits of one call over the whole prompt, because every op except attention is row-independent and attention
rows depend only on the cache contents and the query position:
- window and quantised-window modes: exact (each query row has its own visible set; no trailing keys);
- full and quantised-full modes: exact up to the zero-sign corner above (a one-shot row takes trailing masked
  steps that a chunk's last rows do not).

**Not promised.** Closeness of any opt-in mode to the full model; re-positioned (StreamingLLM) keys; paged or
shared caches across sequences (PLAN_NEXT E).

**Evidence:** `rustmlx/tests/kvcache.rs` and the `reference::kvcache` tests: KV quantise GPU == CPU ==
`reference::quant::quantize` (all dtypes, groups 32/64, bits 4/8, ±0, subnormals, constant groups, non-finite
poison); KV attention GPU == CPU == a hand-written reference over the visible set, in every mode and dtype,
single and multi-row, with the ring wrapped many times; window cache == full cache + window mask (decode, S = 0);
window ≥ length == full cache; quantised attention == attention over the dequantised copy; the multi-row schedule == the per-row kernels
(with forced -0 chains and 0 · inf at invisible keys); chunked == one-shot
prefill on synthetic models in every mode; bounded live buffers over 10k+ decode steps; the mutation checks
listed there.

## Rules for future ops
- **Comparisons and boolean casts** (`any`, `all`, `astype(bool)` when added) flush operands by bit
  manipulation before comparing, as max, argmax and the comparison ops above already do. Hardware may
  treat subnormal compare operands as zero; MLX has reported `any` and `astype(bool)` doing so. The
  result must not depend on that.
- **Rounding mode.** Metal cannot select the f32 arithmetic rounding mode. Round-to-nearest-even is a
  measured property (`fpcheck`'s exhaustive and boundary sweeps), never an assumption, so every new chip
  or OS is re-checked.
- **Conversion rounding.** Conversion rounding is the MSL 3.2 default (ties-to-even), measured. The
  language version is pinned, and Metal 4's conversion-rounding controls are not used. Narrowing to bf16
  is done by bit manipulation regardless, because the hardware conversion flushes subnormals.

## Not promised

- The accumulation order of `simdgroup_matrix`. It is undocumented and may change. Any kernel that uses it is an
  opt-in T1 fast path with its own empirical characterisation, never T2.
- Any Metal math-library transcendental (`exp`, `log`, `tanh`, ...), even with precise functions enabled.
- Behaviour under fast or relaxed math, or with contraction enabled.
- Stability across OS, Xcode or GPU changes without re-running `fpcheck --full`.
- NaN payloads (outputs are canonicalised).
- f64 (Apple GPUs have none).

## Test obligations

- Changing a primitive in `reference::ops`, the prelude pragmas, `CompileOptions::bit_exact()`, or the pinned
  language version requires `fpcheck --full` to report CONTRACT INTACT before the change is merged.
- Every new kernel ships with a bit-exact test against its `reference` twin. Unary f16/bf16 ops are tested
  exhaustively (2^16 inputs); unary f32 ops get an exhaustive 2^32 sweep where it's cheap (~1–5 s), and otherwise
  dense sampling of the boundaries.
- Every new machine or OS: run `fpcheck --full` and commit its record under `docs/fp-baselines/`.
- Every new arithmetic kernel gets a **non-equivalent** mutation check, one that changes the number or
  order of roundings (an `fma`, a reassociation, a reordered loop), which the GPU==CPU test must catch.
  Commuting the operands of a single IEEE `+` or `*` is bit-identical, so it is not a valid mutation (seen
  with RoPE: swapping `a*c + b*s` to `b*s + a*c` passes, as it should; fusing to `fma` is caught).

## Running

```
cargo run  --release -p kernels --bin fpcheck -- --full   # versioned contract check -> docs/fp-baselines/
cargo test --release                                     # fast suite (~1 s of GPU work)
cargo test --release -- --ignored --nocapture            # exhaustive 2^32 sweeps (~10 s total)
```

Run both on every macOS or Xcode update and on every new chip.
