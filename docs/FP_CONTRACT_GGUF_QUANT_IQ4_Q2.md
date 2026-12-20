# Floating-Point Contract: `Q2_K`, `Q2_K_S`, `IQ4_NL`, and `IQ4_XS` GGUF Encoders

Companion to [FP_CONTRACT.md](FP_CONTRACT.md) ("GGUF quantisation (encoder)"),
[fp-contract/gguf-quantiser.md](fp-contract/gguf-quantiser.md),
[FP_CONTRACT_GGUF_QUANT_EXT.md](FP_CONTRACT_GGUF_QUANT_EXT.md), and [QUANTIZE.md](QUANTIZE.md).
Defines the deterministic per-row `reference::gguf_quant` encoders and `rustmlx::gguf_quantize`
tensor-mixing rules for `Q2_K`, `Q2_K_S`, `IQ4_NL`, and `IQ4_XS` (both plain and `--imatrix`
importance-weighted), matching Homebrew `llama.cpp` 1.2.0 / `ggml` 1.3.0 (`7b923e60a`; derived from the 1.1.1 / `ggml` 1.2.0 source at `1579b02`, AppleClang
arm64) byte-for-byte.

All arithmetic runs exclusively through `reference::ops::ieee` (`add`, `sub`, `mul`, `div`, `fma`, `sqrt`: plain IEEE-754 binary32, subnormals kept, as llama.cpp on the CPU)
and `reference::fp` (`f32_to_f16`, `f16_to_f32`), with non-finite input or importance
weights and `f16` scale overflow rejected fail-closed (`Err`).

---

## 1. `Q2_K` (`84` bytes per `256` values: `scales[16]`, `qs[64]`, `f16 d`, `f16 dmin`)

### 1.1 Plain (`weights == None`, `quantize_row_q2_K_ref`)

For each 256-element super-block `x` (`16` sub-blocks `xs` of `16` values, `j in 0..16`):

1. **Sub-block search (`make_qkx2::<16>` with `nmax = 3`, `rmin = -0.5`, `rdelta = 0.1`, `nstep = 15`, `use_mad = true`):**
   - Sub-block weights `w[l] = |xs[l]|` for `l in 0..16` (no `av_x` term).
   - Shared `make_qkx2` search (`fp-contract/gguf-quantiser.md` Q4_K steps 1–5 over `N = 16`), except
     `use_mad = true` replaces `mul(diff, diff)` with `|diff|` in both error accumulations:
     `best = fma(w[i], |diff|, best)` and `cur = fma(w[i], |e_i|, cur)`.
   - Returns `(scales[j], mins[j])` (error if either is `NaN`).
   - Track running maxima from `+0.0` via strict `>`:
     if `scales[j] > max_scale` then `max_scale = scales[j]`;
     if `mins[j] > max_min` then `max_min = mins[j]`.
2. **4-bit sub-block scale/min coding (`q4scale = 15.0`):**
   - If `max_scale > 0.0`:
     `iscale = div(15.0, max_scale)`;
     `sc_lo[j] = nearest_int(mul(iscale, scales[j])) as u8` for `j in 0..16`;
     `d16 = scale16(div(max_scale, 15.0))`.
     Else `sc_lo = [0; 16]`, `d16 = 0`.
   - If `max_min > 0.0`:
     `iscale = div(15.0, max_min)`;
     `sc_hi[j] = nearest_int(mul(iscale, mins[j])) as u8` for `j in 0..16`;
     `dmin16 = scale16(div(max_min, 15.0))`.
     Else `sc_hi = [0; 16]`, `dmin16 = 0`.
   - `sc_bytes[j] = (sc_lo[j] & 0xf) | ((sc_hi[j] & 0xf) << 4)` (in `_ref`, `0 <= scales[j] <= max_scale`
     so `sc_lo[j]` and `sc_hi[j]` are already in `0..=15`).
3. **Final quants & super-block packing:**
   - For each `j in 0..16`, `dj = mul(f16_to_f32(d16), (sc_bytes[j] & 0xf) as f32)`:
     if `dj != 0.0`, `dm = mul(f16_to_f32(dmin16), (sc_bytes[j] >> 4) as f32)` and for `i in 0..16`:
     `big_l[16 * j + i] = nearest_int(div(add(xs[i], dm), dj)).clamp(0, 3) as u8`
     (if `dj == 0.0`, `big_l[16 * j..16 * j + 16]` keeps `make_qkx2`'s `L`).
   - Pack `qs[64]` across `2` halves `h in 0..2` of `128` elements (`l in 0..32`):
     `qs[32 * h + l] = big_l[128 * h + l] | (big_l[128 * h + 32 + l] << 2) | (big_l[128 * h + 64 + l] << 4) | (big_l[128 * h + 96 + l] << 6)`.
   - Emit `sc_bytes[16]`, `qs[64]`, `d16` (2 LE bytes), `dmin16` (2 LE bytes) (`84` bytes total).

### 1.2 Importance-Weighted (`weights == Some(qw)`, `quantize_row_q2_K_impl`)

For each 256-element super-block `(x, qw)`:

1. `sum_x2` accumulated left-to-right over `v in x[0..256]` via unfused `add(s, mul(v, v))` from `+0.0`;
   `sigma2 = mul(sum_x2, 1.0 / 256.0)` (`0.00390625`, exact power of two — note **no** factor of `2.0`,
   matching `quantize_row_q2_K_impl` in `libggml-base`).
2. For each sub-block `j in 0..16`:
   - `w[l] = mul(qw[16 * j + l], sqrt(fma(xs[l], xs[l], sigma2)))` for `l in 0..16`.
   - `sw[j]` accumulated left-to-right over `w[0..16]` via `add(s, w[l])` from `+0.0`.
   - `(scales[j], mins[j]) = make_qkx3::<16>(xs, &w, 3, &mut big_l[16 * j..16 * j + 16])`
     (`nmax = 3, rmin = -0.9, rdelta = 0.05, nstep = 36, use_mad = false`; error if `NaN`).
3. Weighted 4-bit scale/min coding via `make_qp::<16>` (`nmax = 15`):
   - `dm = make_qp::<16>(&scales, &sw, 15, &mut ls)` -> `d16 = scale16(dm)`.
   - `mm = make_qp::<16>(&mins, &sw, 15, &mut lm)` -> `dmin16 = scale16(mm)`.
   - `sc_bytes[j] = ls[j] | (lm[j] << 4)` in `u8` for `j in 0..16` (matching `Ls[j] | (Lm[j] << 4)` /
     `shl.16b` + `orr.16b` without masking `ls[j]` when a sparse sub-block yields a negative `scales[j]`).
4. Final quants and `84`-byte emission are identical to step 3 of section 1.1.

---

## 2. `IQ4_NL` (`18` bytes per `32` values) and `IQ4_XS` (`136` bytes per `256` values)

Both formats use the fixed non-linear 16-entry signed grid
`KVALUES_IQ4NL = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113]`
and `quantize_row_iq4_nl_impl` (`ntry = 7` for both plain and `--imatrix` paths in
`ggml_quantize_chunk` -> `quantize_iq4_nl` / `quantize_iq4_xs`).

### 2.1 Grid Lookup (`best_index_int8(x)`)

1. If `x <= -127.0` return `0`; if `x >= 113.0` return `15`.
2. Binary search `(ml, mu) = (0, 15)`: while `mu - ml > 1`, `mav = (ml + mu) / 2`;
   if `x < KVALUES_IQ4NL[mav] as f32` then `mu = mav` else `ml = mav`.
3. Return `if sub(x, KVALUES_IQ4NL[mu - 1] as f32) < sub(KVALUES_IQ4NL[mu] as f32, x) { (mu - 1) as u8 } else { mu as u8 }`.

### 2.2 Shared Sub-Block Scale Search (`SB = 32` for `IQ4_NL`, `SB = 256` for `IQ4_XS`, `ntry = 7`)

For each block `x[0..SB]`:

1. When `weights == Some(qw)`:
   `sum_x2` accumulated left-to-right over `v in x[0..SB]` via `fma(v, v, s)` from `+0.0`;
   `sigma2 = mul(sum_x2, 2.0 / SB as f32)` (`0.0625` for `SB = 32`, `0.0078125` for `SB = 256`).
2. Initialise `(amax_scale, max_scale) = (0.0, 0.0)`.
3. For each 32-element sub-block `ib in 0..(SB / 32)` (`xb = &x[32 * ib..32 * ib + 32]`):
   - Weights `w[j]` (`j in 0..32`):
     with `qw`, `mul(qw[32 * ib + j], sqrt(fma(xb[j], xb[j], sigma2)))`;
     without `qw`, `mul(xb[j], xb[j])`.
   - Find `(amax, max)` from `(0.0, 0.0)`: if `|xb[j]| > amax` then `(amax, max) = (|xb[j]|, xb[j])`.
   - If `amax < GROUP_MAX_EPS` (`1e-15f32`): `scales[ib] = 0.0`, continue.
   - Initial inverse scale (`ntry = 7 > 0`): `d0 = div(-max, -127.0)`, `id0 = div(1.0, d0)`.
   - Pass evaluation at inverse scale `id`:
     from `(sumqx, sumq2) = (0.0, 0.0)`, for `j in 0..32`:
     `l = best_index_int8(mul(id, xb[j]))`, `q = KVALUES_IQ4NL[l as usize] as f32`,
     `wq = mul(w[j], q)`, `sumqx = fma(wq, xb[j], sumqx)`, `sumq2 = fma(wq, q, sumq2)`.
   - Evaluate at `id0`; set `d = if sumq2 > 0.0 { div(sumqx, sumq2) } else { 0.0 }`, `best = mul(d, sumqx)`.
   - Refinement grid (`itry in -7i32..=7`):
     `id = div((itry - 127) as f32, max)`; evaluate `(sumqx, sumq2)`;
     if `sumq2 > 0.0 && mul(sumqx, sumqx) > mul(best, sumq2)`:
     `d = div(sumqx, sumq2)`, `best = mul(d, sumqx)`.
  - Error if `d.is_nan() || sumqx0.is_nan() || sumq20.is_nan()`. Set `scales[ib] = d`;
     if `|d| > amax_scale` then `(amax_scale, max_scale) = (|d|, d)`.

### 2.3 Finalisation and Packing

- **`IQ4_NL` (`SB = 32`, `18` bytes: `f16 d`, `qs[16]`):**
  1. `d16 = scale16(scales[0])`.
  2. Unconditionally compute `id = if scales[0] != 0.0 { div(1.0, scales[0]) } else { 0.0 }` and
     `L[j] = best_index_int8(mul(id, x[j]))` for `j in 0..32` (on a zero block, `d16 = 0` and
     `L[j] = best_index_int8(0.0) = 8`, dequantising to `0 * 1 = 0`).
  3. Pack `d16` (2 LE bytes), then `qs[j] = L[j] | (L[j + 16] << 4)` for `j in 0..16`.

- **`IQ4_XS` (`SB = 256`, `136` bytes: `f16 d`, `u16 scales_h`, `scales_l[4]`, `qs[128]`):**
  1. `d_f32 = mul(max_scale, -0.03125)` (`-max_scale / 32`, exact); `d16 = scale16(d_f32)`.
  2. `id = if d_f32 != 0.0 { div(1.0, d_f32) } else { 0.0 }` (uses unrounded `f32` `d_f32`, not `f16_to_f32(d16)`).
  3. Initialise `scales_h = 0u16`, `scales_l = [0u8; 4]`. For `ib in 0..8`:
     - `l = nearest_int(mul(id, scales[ib])).clamp(-32, 31)`.
     - `dl = mul(d_f32, l as f32)`; `idl = if dl != 0.0 { div(1.0, dl) } else { 0.0 }`.
     - For `j in 0..32`: `L[32 * ib + j] = best_index_int8(mul(idl, x[32 * ib + j]))`.
     - `u = (l + 32) as u8`;
       `scales_l[ib / 2] |= (u & 0xf) << (4 * (ib % 2))`;
       `scales_h |= u16::from(u >> 4) << (2 * ib)`.
  4. Pack `qs[128]`: for `i in 0..8, j in 0..16`, `qs[16 * i + j] = L[32 * i + j] | (L[32 * i + 16 + j] << 4)`.
  5. Emit `d16` (2 LE bytes), `scales_h` (2 LE bytes), `scales_l[4]`, `qs[128]`.

---

## 3. `llama-quantize` File Types, Fallbacks, and Tensor-Mixing Rules

### 3.1 `general.file_type` and Row-Length Fallbacks

| `QuantType` | CLI names | `general.file_type` | Base `GgmlType` | Non-divisible row fallback (`nx % 32 == 0`) |
|---|---|---:|---|---|
| `Q2K` / `Q2KPure` | `q2_k`, `q2_k_m` / `q2_k_pure` | `10` | `Q2_K` | `Q4_0` (`F16` if `nx % 32 != 0`) |
| `Q2KS` | `q2_k_s` | `21` | `Q2_K` | `Q4_0` (`F16` if `nx % 32 != 0`) |
| `IQ4NL` / `IQ4NLPure` | `iq4_nl` / `iq4_nl_pure` | `25` | `IQ4_NL` | `F16` (`nx % 32 != 0`) |
| `IQ4XS` / `IQ4XSPure` | `iq4_xs` / `iq4_xs_pure` | `30` | `IQ4_XS` | `IQ4_NL` (`F16` if `nx % 32 != 0`) |

### 3.2 Tensor-Mixing Rules (Non-Pure `Q2K`, `Q2KS`, `IQ4NL`, `IQ4XS`)

Let `n_gqa = head_count / head_count_kv` (`1` if `head_count_kv` is absent or zero):

1. `output.weight` or tied `token_embd.weight`: `Q6_K` (`Q8_0` if `nx % 256 != 0`).
2. `n_expert == 8` (Mixtral-style 8-expert MoE):
   - `AttnK` and `AttnV` -> `Q8_0`.
   - `AttnOut` -> `Q5_K` for `Q2K`, `IQ4NL`, and `IQ4XS` (stays `Q2_K` for `Q2KS`).
3. Otherwise (`n_expert != 8`):
   - **`Q2K` (`MOSTLY_Q2_K`):**
     - `AttnV`: `Q5_K` if `is_70b`, else `Q4_K` if `n_gqa >= 4`, else `Q3_K`.
     - `AttnOut`: `Q3_K`.
     - `FfnDown`: `Q3_K`.
   - **`Q2KS` (`MOSTLY_Q2_K_S`):**
     - Requires `--imatrix` (`has_imatrix == true`); refused fail-closed (`Err`) without an importance
       matrix, matching `llama-quantize`.
     - `AttnV`: `if n_gqa >= 4 { if is_70b { Q5_K } else { Q4_K } } else { Q2_K }`.
     - `AttnOut`: `Q2_K`.
     - `FfnDown`: `if idx < total / 8 { Q4_K } else { Q2_K }`.
   - **`IQ4NL` and `IQ4XS` (`MOSTLY_IQ4_NL` / `MOSTLY_IQ4_XS`):**
     - `AttnV`: `if n_gqa >= 4 { Q5_K } else { base }`.
     - `FfnDown`: `if !has_imatrix && idx < total / 8 { Q5_K } else { base }`.
