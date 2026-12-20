# FP Contract: GGUF Quantisation Encoder (`reference::gguf_quant`)

Part of [FP_CONTRACT.md](../FP_CONTRACT.md).

### GGUF quantisation (encoder: `reference::gguf_quant`)

The encoder turns f32 rows into the blocks above. It is a host-only reference function (no kernel), so the
contract here is **T0 across machines**: the same input gives the same bytes on every run and machine,
because every step is a `reference::ops` primitive or an exact operation. It mirrors llama.cpp's
`quantize_row_{q8_0,q5_0,q4_K,q5_K,q6_K}_ref` (the path `llama-quantize` takes without an imatrix) and the
weighted `quantize_row_{q5_0,q4_K,q5_K,q6_K}_impl` (with `--imatrix`) op for op, **including the `a*b + c` sites that the Homebrew build of llama.cpp contracts
into one fma** (read from its disassembly; docs/QUANTIZE.md has the derivation). Agreement with llama.cpp is a
measured claim, not part of the contract. Notation: `fma` is `ops::fma` (one rounding), `mul`/`add`/`sub`/`div`/
`sqrt` the ops, `-` on a value an exact negation, `|x|` an exact absolute value, `max(a, b)` means
`a > b ? a : b` with that argument order, `f16(v)` is `fp::f32_to_f16` (RNE; equal on all finite f32 to
ggml's `GGML_FP32_TO_FP16`, checked exhaustively) and `f32(h)` the exact widening.

- **Input.** One row of K f32 values (f16/bf16 widened exactly first), K a multiple of the block size. Any
  NaN or ±inf element is an error (llama.cpp would write a block that its own `ggml_validate_row_data`
  rejects). Arithmetic is plain IEEE-754 binary32 with subnormals kept (`reference::ops::ieee`), as llama.cpp
  computes on the CPU; subnormal inputs and intermediates are kept, not flushed. A block whose stored f16
  scale would overflow (`f16(d)` infinite, e.g. a Q8_0 block with `amax > 65504·127`) is an error, and so is a
  sub-block whose scale search overflows to NaN (possible only for inputs far beyond any f16 scale). Optional
  per-value importance weights `qw` (one per input value; from an imatrix) select the weighted path below;
  Q8_0 ignores them as llama.cpp does. A non-finite weight is an error; subnormal weights are kept.
- **`nearest_int(v)`** = `(bits(add(v, 12582912.0)) & 0x7fffff) - 0x400000` as i32 (round half to even for
  `|v| ≤ 2^22 - 1`; llama.cpp asserts that range in debug builds and computes the same bits otherwise).
  `clamp(l, a, b)` = `max(a, min(b, l))` in integers.
- **Q8_0** (per block of 32): `amax = max(amax, |x_j|)` from +0 in j order; `d = div(amax, 127)`;
  `id = d != 0 ? div(1, d) : 0`; stored `d16 = f16(d)`; `q_j = round_half_away(mul(x_j, id))` as i8 (`|q| ≤ 127`).
  The quants use the unrounded f32 `d`, not `d16`, as llama.cpp does.
- **Q4_K** (per super-block of 256; sub-block j = elements 32j..32j+32):
  - `sum_x2 = add(sum_x2, mul(x_l, x_l))` from +0 in l order (not fused: the build splits it);
    `av_x = sqrt(div(sum_x2, 32))`; weights `w_l = add(av_x, |x_l|)`.
  - `(scale_j, mmin_j) = make_qkx2(x, w)` with nmax = 15, rmin = -1, rdelta = 0.1f, nstep = 20, squared error:
    1. `min = max = x_0`, `sum_w = w_0`, `sum_x = mul(w_0, x_0)`; for i = 1..32: `if x_i < min {min = x_i}`,
       `if x_i > max {max = x_i}`, `sum_w = add(sum_w, w_i)`, `sum_x = fma(w_i, x_i, sum_x)`.
    2. `if min > 0 {min = +0}`. If `max == min`: all L = 0, return `(0, -min)`.
    3. `iscale = div(15, sub(max, min))`, `scale = div(1, iscale)`. For each i:
       `L_i = clamp(nearest_int(mul(iscale, sub(x_i, min))), 0, 15)`,
       `diff = sub(fma(scale, L_i, min), x_i)`, `best = fma(w_i, mul(diff, diff), best)` (from +0).
    4. For `is` = 0..=20, with the **current** `min` (an accepted candidate replaces it for the later ones):
       `iscale = div(add(fma(is, 0.1f, -1), 15), sub(max, min))`;
       `l_i = clamp(nearest_int(mul(iscale, sub(x_i, min))), 0, 15)`; from +0:
       `sum_l = fma(w_i, l_i, sum_l)`, `t = mul(w_i, l_i)`, `sum_l2 = fma(t, l_i, sum_l2)`,
       `sum_xl = fma(t, x_i, sum_xl)`. `D = fma(sum_w, sum_l2, -mul(sum_l, sum_l))`. If `D > 0`:
       `s = div(fma(sum_w, sum_xl, -mul(sum_x, sum_l)), D)`, `m = div(fma(sum_l2, sum_x, -mul(sum_l, sum_xl)), D)`;
       if `m > 0` then `m = +0`, `s = div(sum_xl, sum_l2)`; `err = fma(w_i, mul(e_i, e_i), err)` from +0 with
       `e_i = sub(fma(s, l_i, m), x_i)`; if `err < best`: `L = l`, `best = err`, `scale = s`, `min = m`.
    5. Return `(scale, -min)`.
  - `max_scale`, `max_min` = running `max` from +0 (strict `>`) of the scales and of the mins.
    `inv_s = max_scale > 0 ? div(63, max_scale) : 0` (same for `inv_m`). The 6-bit codes are
    `ls_j = min(63, nearest_int(mul(inv_s, scale_j)) as u8)`, `lm_j = min(63, nearest_int(mul(inv_m, mmin_j)) as u8)`
    (`as u8` keeps the low 8 bits), packed by `get_scale_min_k4`'s inverse: j < 4: `scales[j] = ls`,
    `scales[j+4] = lm`; j ≥ 4: `scales[j+4] = (ls & 15) | (lm & 15) << 4`, `scales[j-4] |= (ls >> 4) << 6`,
    `scales[j] |= (lm >> 4) << 6`. `d = f16(div(max_scale, 63))`, `dmin = f16(div(max_min, 63))`.
  - Final quants: for each j, `dj = mul(f32(d), sc_j)` (the stored 6-bit code); if `dj == 0` the sub-block
    keeps make_qkx2's L; else `dm = mul(f32(dmin), m_j)` and `L_i = clamp(nearest_int(div(add(x_i, dm), dj)), 0, 15)`.
- **Q6_K** (per super-block of 256; sub-block ib = elements 16ib..16ib+16):
  - `scale_ib = make_qx(x)` with nmax = 32 and weights `w_i = mul(x_i, x_i)`:
    1. `amax = 0, mx = 0`; for each i: if `|x_i| > amax` then `amax = |x_i|`, `mx = x_i`. If `amax < 1e-15f`:
       all L = 0, return 0.
    2. `iscale = div(-32, mx)`; for each i: `l = clamp(nearest_int(mul(iscale, x_i)), -32, 31)`, `L_i = l + 32`,
       `sumlx = fma(mul(x_i, w_i), l, sumlx)`, `suml2 = fma(mul(w_i, l), l, suml2)` (from +0).
       `scale = suml2 != 0 ? div(sumlx, suml2) : 0`, `best = mul(sumlx, scale)`.
    3. For `is` = -9..=9, is ≠ 0: `iscale = div(-fma(is, 0.1f, 32), mx)`; recompute `sumlx`, `suml2` as in 2
       (without storing L). If `suml2 > 0` and `mul(sumlx, sumlx) > mul(best, suml2)`: store that pass's L,
       `scale = div(sumlx, suml2)`, `best = mul(sumlx, scale)`. Return `scale`.
  - `max_scale` = the scale of largest `|scale|` (first on ties, strict `>` from 0). If that magnitude is below
    `1e-15f` the whole block is zero bytes. Else `iscale = div(-128, max_scale)`, `d = f16(div(1, iscale))`,
    `scales[ib] = min(127, nearest_int(mul(iscale, scale_ib))) as i8`.
  - Final quants: `dj = mul(f32(d), scales[j])`; if `dj == 0` the sub-block keeps make_qx's L; else
    `L_i = clamp(nearest_int(div(x_i, dj)), -32, 31) + 32`. Packed into `ql`/`qh` as in the block layout.
- **Weighted Q4_K** (`qw` given; llama.cpp `quantize_row_q4_K_impl`, the path `llama-quantize --imatrix`
  takes), per super-block of 256:
  - `sum_x2 = add(sum_x2, mul(x_l, x_l))` over all 256 values from +0 in l order (not fused);
    `sigma2 = div(mul(2, sum_x2), 256)`; weights `w_l = mul(qw_l, sqrt(fma(x_l, x_l, sigma2)))` (fused);
    `sw_j = add(sw_j, w_l)` over the sub-block from +0 in l order.
  - `(scale_j, mmin_j) = make_qkx3(x, w)`: make_qkx2 above (steps 1, 3, 4, 5, same fused sites) with
    rmin = -0.9f, rdelta = 0.05f and `is` = 0..=36; step 2 returns `(0, -min)` with all L = 0 when
    `max <= min`; and in the search `v = mul(iscale, sub(x_i, min))`, `l_i = v > 0 ? nearest_int(v < 15 ? v : 15) : 0`.
  - `(d_b, Ls) = make_qp(scale, sw)` and `(m_b, Lm) = make_qp(mmin, sw)`, with n = 8, nmax = 63, L as u8
    (`as u8` keeps the low 8 bits; `l` below is the i32 before that cast):
    1. `max = max(max, v_j)` from +0. If `max < 1e-15f`: all L = 0, return 0.
    2. `iscale = div(63, max)`, `L_j = nearest_int(mul(iscale, v_j)) as u8`, `ns = div(-1, iscale)`;
       `best = fma(mul(sw_j, e_j), e_j, best)` from +0 with `e_j = fma(ns, L_j, v_j)`.
    3. For `is` = -4..=4, is ≠ 0: `iscale' = div(fma(is, 0.1f, 63), max)`, `ns' = div(-1, iscale')`,
       `l_j = min(63, nearest_int(mul(iscale', v_j)))`, `err = fma(mul(sw_j, e_j), e_j, err)` from +0 with
       `e_j = fma(ns', l_j, v_j)`; if `err < best`: `best = err`, `iscale = iscale'`.
    4. From +0: `l_j = min(63, nearest_int(mul(iscale, v_j)))`, `L_j = l_j as u8`,
       `sumlx = fma(mul(v_j, sw_j), l_j, sumlx)`, `suml2 = fma(mul(sw_j, l_j), l_j, suml2)`.
    5. Up to 5 rounds, stopping after a round that changes nothing; for j in order:
       `slx = fma(-mul(v_j, sw_j), L_j, sumlx)`; if `slx > 0`: `sl2 = fma(-mul(L_j, sw_j), L_j, suml2)`; if `sl2 > 0`:
       `n = min(63, nearest_int(div(mul(v_j, sl2), slx)))`; if `n != L_j`: `slx = fma(mul(sw_j, v_j), n, slx)`,
       `sl2 = fma(mul(sw_j, n), n, sl2)`, and if `mul(suml2, mul(slx, slx)) > mul(mul(sumlx, sumlx), sl2)`:
       `L_j = n as u8`, `sumlx = slx`, `suml2 = sl2`.
    6. Return `suml2 > 0 ? div(sumlx, suml2) : 0`.
  - Codes packed as in the plain path from `ls = Ls_j`, `lm = Lm_j` (bits above the 6 kept are dropped as
    the u8 stores drop them: `scales[j-4] |= ((ls >> 4) & 3) << 6`); `d = f16(d_b)`, `dmin = f16(m_b)`;
    final quants exactly as in the plain path (a zero `dj` keeps make_qkx3's L).
- **Weighted Q6_K** (`quantize_row_q6_K_impl`): the plain Q6_K with make_qx's weights `w_i = qw_i` in place of
  `mul(x_i, x_i)`; every other step and fused site is unchanged (the same machine code serves both).
- **Q5_0** (per block of 32; `quantize_row_q5_0_ref`): `amax`, `mx` from 0: if `amax < |x_j|` (strict, so the
  first of equal magnitudes) then `amax = |x_j|`, `mx = x_j`. `d = div(mx, -16)` (= `mul(mx, -1/16)`),
  `id = d != 0 ? div(1, d) : 0`, stored `f16(d)`. Quants from the f32 `id`:
  `q_j = min(31, trunc(add(mul(x_j, id), 16.5)) as i8)` (not fused; `trunc` toward zero, as `(int8_t)`). Packed:
  `qs[j] = (q_j & 15) | (q_{j+16} & 15) << 4`, bit 4 of `q_j` to bit j of the little-endian u32 `qh`.
- **Weighted Q5_0** (`quantize_row_q5_0_impl`; the weights cover **one whole row**: `sigma2` is per row):
  `sum_x2 = fma(x_i, x_i, sum_x2)` over the row from +0 in order (**fused**, unlike Q4_K's), `sigma2 =
  div(sum_x2, f32(K))`; per block `w_j = mul(qw_j, sqrt(fma(x_j, x_j, sigma2)))`; `d = make_qx(x, w)` with n = 32,
  nmax = 16 (Q6_K's make_qx above with 16 for 32 and the weights `w`; `q_j = l_j + 16`), stored `f16(d)`; no
  recomputation of the quants; packed as Q5_0.
- **Q5_K** (`quantize_row_q5_K_ref`): Q4_K's plain path with nmax = 31: `make_qkx2` with nmax = 31, rmin = -0.5,
  rdelta = 0.1f, nstep = 15 (`is` = 0..=15; candidate `iscale = div(add(fma(is, 0.1f, -0.5), 31), sub(max, min))`;
  clamps to [0, 31]); the same 6-bit codes, `d`, `dmin`; final `L_i = clamp(nearest_int(div(add(x_i, dm), dj)), 0, 31)`
  (a zero `dj` keeps make_qkx2's L). Packed: for n = 0, 64, 128, 192 (pair c = n/64) and j < 32: `l1 = L[n+j]`,
  `l2 = L[n+j+32]`; if `l1 > 15` then `l1 -= 16`, `qh[j] |= 1 << 2c`; if `l2 > 15` then `l2 -= 16`,
  `qh[j] |= 2 << 2c`; `qs[32c + j] = l1 | l2 << 4`.
- **Weighted Q5_K** (`quantize_row_q5_K_impl`): weighted Q4_K with nmax = 31 in make_qkx3 and in the final
  clamp, `ls = min(63, Ls_j)` and `lm = min(63, Lm_j)` before packing (Q4_K's impl has no `min`), packed as Q5_K.
- **Weights from an imatrix** (llama-quantize's `quant_weights`; `rustmlx::imatrix`): for a tensor with rows of
  K values, `qw` of column c is `div(in_sum2[c], f32(count))` (GGUF imatrix; `count` = the entry's `counts`
  rounded to an integer; a zero count gives 1) or `div(sums[c], f32(ncall))` (legacy `.dat`; ncall 0 gives
  `sums[c]`), the same for every row.
- **Equivalences that are not mutants.** `div(sum_x2, 32)` and `mul(sum_x2, 2^-5)` are identical; so are
  `-(a·b)` and `a·(-b)`, and `div(-32, mx)` and `-div(32, mx)`. The two candidate grids are fusion-independent:
  `add(fma(is, 0.1f, -1), 15)` equals `add(add(mul(is, 0.1f), -1), 15)` for every is in 0..=20, and
  `fma(is, 0.1f, 32)` equals `add(mul(is, 0.1f), 32)` for every is in -9..=9 (unit test). Every other fused
  site, unfused, and the unfused `sum_x2`, fused, **change bytes** (mutants in docs/QUANTIZE.md).
- **Where it can differ from llama.cpp.** Not on subnormals: like llama.cpp on the CPU, the encoder keeps
  them (`ops::ieee`). Subnormal inputs, tiny values whose products are subnormal, and tiny weights match
  libggml-base byte for byte (ignored `reference/tests/gguf_quant_reference.rs::subnormal_rows_match_ggml`).
  Until Dec 2026 the encoder flushed them (GPU DAZ/FTZ), and could differ there. And llama.cpp's own bits depend on its compiler's contraction
  choices: another build (another compiler, `-ffp-contract=off`, or a different vectoriser decision) can
  quantise differently, while this encoder does not change.
- **Reference pin:** Homebrew llama.cpp 1.2.0 (build 13368, commit 7b923e60a) / ggml 1.3.0. The opt-in
  parity tests are whole-file byte-identical to it; its tensor infos have 4 dimensions padded with 1s,
  which our quantiser writes too.
- **Measured agreement** (historical: Homebrew llama.cpp 1.1.1 / ggml 1.2.0, commit 1579b02, AppleClang 21, M3 Ultra):
  byte-identical to `quantize_row_{q8_0,q5_0,q4_K,q5_K,q6_K}_ref` on 23,040 Q8_0 / Q5_0 and 2,880 Q4_K / Q5_K /
  Q6_K blocks of 12 distributions, to the weighted `quantize_{q8_0,q5_0,q4_K,q5_K,q6_K}` on the same blocks
  with 7 weight sets and on 20,000 `make_qp_quants` stress blocks (all pinned as hashes); and the Q8_0, Q6_K
  and Q4_K_M files of Qwen3-Embedding-0.6B (from its F16 copy, 595.7M weights) are byte-identical to
  `llama-quantize`'s, whole file included, with and without `--imatrix`.
- Evidence: `reference::gguf_quant` unit tests (hand-worked Q8_0/Q4_K/Q6_K blocks, zero/subnormal/±max/
  spike rows, NaN/inf/overflow errors, round-trip bounds: Q8_0 `|x - w| <= d/2 + 127|d - f16(d)|`, k-quants
  nearest grid point; determinism; weighted: Q6_K with weights x² equals the plain path, subnormal weights
  read as zero), `reference/tests/gguf_quant_reference.rs` (pinned hashes; ignored harness comparison),
  `rustmlx/tests/gguf_quantize.rs` (file driver, imatrix, 70B plan; ignored `llama-quantize` comparisons).
  Mutants: listed in docs/QUANTIZE.md with the ones that survive as equivalent or unobservable forms.

