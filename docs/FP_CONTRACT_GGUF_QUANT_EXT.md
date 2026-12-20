# Floating-Point Contract: Extended GGUF Quantisation Encoders (`Q4_0`, `Q5_1`, `Q3_K`)

Companion to [FP_CONTRACT.md](FP_CONTRACT.md) ("GGUF quantisation (encoder)") and
[QUANTIZE.md](QUANTIZE.md). Defines the deterministic per-row `reference::gguf_quant` encoders for
`Q4_0`, `Q5_1`, and `Q3_K` (both the plain `_ref` path without importance weights and the
`--imatrix` weighted `_impl` path), matching Homebrew `llama.cpp` 1.2.0 / `ggml` 1.3.0 (`7b923e60a`; derived from the 1.1.1 / `ggml` 1.2.0 source at `1579b02`,
AppleClang arm64) byte-for-byte.

All arithmetic runs through `reference::ops::ieee` (`add`, `sub`, `mul`, `div`, `fma`, `sqrt`: plain IEEE-754 binary32, subnormals kept, as llama.cpp on the CPU) and
`reference::fp` (`f32_to_f16`, `f16_to_f32`), with non-finite input or importance weights
and `f16` scale overflow rejected fail-closed (`Err`).

---

## 1. `Q4_0` (`18` bytes per `32` values: `f16 d`, `qs[16]`)

### 1.1 Plain (`weights == None`, `quantize_row_q4_0_ref`)

For each 32-element block `blk`:
1. `amax` and signed `mx` (first on ties): starting from `(amax, mx) = (0.0, 0.0)`, for `v` in
   `blk`: if `amax < |v|` then `(amax, mx) = (|v|, v)`.
2. `d = mul(mx, -0.125)` (`-1/8` is exact in IEEE `f32`), `id = if d != 0.0 { div(1.0, d) } else { 0.0 }`.
3. Stored scale `d16 = scale16(d)` (`f32_to_f16`, error on Inf/NaN).
4. Quants (against unrounded `f32` `id`, unfused `fmul` + `fadd`):
   for `j in 0..32`, `q[j] = ((add(mul(blk[j], id), 8.5) as i32 as i8).min(15)) as u8`.
   (A zero block stores `d = +0.0` or `-0.0` from `mul(0.0, -0.125) = -0.0` when `mx == +0.0`, and
   `q[j] = 8` everywhere.)
5. Pack `d16` (2 LE bytes), then `16` nibble bytes `(q[j] & 0xf) | ((q[j + 16] & 0xf) << 4)` for
   `j in 0..16`.

### 1.2 Importance-Weighted (`weights == Some(qw)`, `quantize_row_q4_0_impl`, per tensor row)

1. Whole-row mean square (fused scalar `fmadd` loop):
   `sum_x2` accumulated left-to-right over `v` in `row` via `fma(v, v, s)` from `+0.0f32`;
   `sigma2 = div(sum_x2, row.len() as f32)`.
2. For each 32-element block `b`:
   - `w[j] = mul(qw[32 * b + j], sqrt(fma(blk[j], blk[j], sigma2)))` for `j in 0..32`.
   - `d = make_qx(blk, 8, Some(&w), &mut q)` (`n = 32, nmax = 8`, `rmse_type = 1`, error if `d.is_nan()`).
   - Stored scale `d16 = scale16(d)`; quants `q[0..32]` (`l + 8` in `0..=15`, not recomputed against
     `f16(d)`) packed into `qs[16]` as above.

---

## 2. `Q5_1` (`24` bytes per `32` values: `f16 d`, `f16 m`, `u32 qh`, `qs[16]`)

### 2.1 Plain (`weights == None`, `quantize_row_q5_1_ref`)

For each 32-element block `blk`:
1. `min` initialised to `f32::MAX` (`0x7f7fffff`), `max` initialised to `-f32::MAX` (`0xff7fffff`);
   for `v` in `blk`: if `v < min` then `min = v`; if `v > max` then `max = v`.
2. `d = div(sub(max, min), 31.0)`, `id = if d != 0.0 { div(1.0, d) } else { 0.0 }`.
3. Stored header `d16 = scale16(d)`, `m16 = scale16(min)`.
4. Quants (against unrounded `f32` `min` and `id`, unfused `fsub`, `fmul`, `fadd`, truncated via
   `fcvtzs` and masked to low byte):
   for `j in 0..32`, `q[j] = (add(mul(sub(blk[j], min), id), 0.5) as i32) as u8`.
5. Pack `d16`, `m16`, `u32 qh` (bit `j` = `(q[j] >> 4) & 1` for `j < 16`, bit `j + 16` =
   `(q[j + 16] >> 4) & 1`), and `16` low-nibble bytes `(q[j] & 0xf) | ((q[j + 16] & 0xf) << 4)`.

### 2.2 Importance-Weighted (`weights == Some(qw)`, `quantize_row_q5_1_impl`, per tensor row)

1. Whole-row `sigma2 = div(sum_x2, row.len() as f32)` with `sum_x2` accumulated via `fma(v, v, s)`.
2. For each 32-element block `b`:
   - `w[j] = mul(qw[32 * b + j], sqrt(fma(blk[j], blk[j], sigma2)))` for `j in 0..32`.
   - `(d, the_min) = make_qkx3(blk, &w, 31, &mut q)` (`n = 32, nmax = 31, rmin = -0.9, rdelta = 0.05, nstep = 36`; error if `d.is_nan() || the_min.is_nan()`).
   - Stored header `d16 = scale16(d)`, `m16 = scale16(-the_min)` (sign bit of `the_min` inverted via
     IEEE negation `-the_min`, matching `mvn` + bit-31 sign assembly in `libggml-base`).
   - Pack `d16`, `m16`, `qh`, and `qs[16]` directly from `make_qkx3`'s `q` (quants are not
     recomputed against `f16(d)` / `f16(m)`).

---

## 3. `Q3_K` (`110` bytes per `256` values: `hmask[32]`, `qs[64]`, `scales[12]`, `f16 d`)

### 3.1 Plain (`weights == None`, `quantize_row_q3_K_ref` / `make_q3_quants` with `do_rmse = true`)

For each 256-element super-block `x` (`16` sub-blocks `xs` of `16` values):
1. **Sub-block search (`make_q3_quants`):**
   - Find `(amax, max)` over `xs[0..16]`: if `|v| > amax` then `(amax, max) = (|v|, v)`.
   - If `amax < GROUP_MAX_EPS` (`1e-15f32`): `l_sub.fill(0)`, `scales[j] = 0.0`.
   - Otherwise:
     - `iscale = div(-4.0, max)` (`fdiv(4.0, max)` then `12582912.0 - (4.0/max) * x[i]`, which is
       identical bit-for-bit to `nearest_int(mul(div(-4.0, max), x[i]))` because IEEE `div(-4.0, max) == -div(4.0, max)` and `mul(-a, b) == -mul(a, b)`).
     - Initial signed quants `ls[i] = nearest_int(mul(iscale, xs[i])).clamp(-4, 3)` for `i in 0..16`.
     - Accumulate `sumlx` and `suml2` from `+0.0f32` in index order `i = 0..16` with unfused `fadd`:
       `w_i = mul(xs[i], xs[i])`; `sumlx = add(sumlx, mul(mul(w_i, xs[i]), ls[i] as f32))`;
       `suml2 = add(suml2, mul(mul(w_i, ls[i] as f32), ls[i] as f32))`.
     - Up to `5` coordinate-refinement sweeps (`it in 0..5`):
       `n_changed = 0`; for `i in 0..16`:
       - `w_i = mul(xs[i], xs[i])`; `lf = ls[i] as f32`;
       - `slx = fma(-mul(xs[i], w_i), lf, sumlx)`; if `slx <= 0.0 || slx.is_nan()` continue;
       - `sl2 = fma(-mul(lf, w_i), lf, suml2)`;
       - `new_l = nearest_int(div(mul(xs[i], sl2), slx)).clamp(-4, 3)`;
       - if `new_l != ls[i]`:
         `nf = new_l as f32`;
         `slx2 = fma(mul(xs[i], w_i), nf, slx)`;
         `sl22 = fma(mul(w_i, nf), nf, sl2)`;
         if `sl22 > 0.0 && mul(suml2, mul(slx2, slx2)) > mul(mul(sumlx, sumlx), sl22)`:
         `ls[i] = new_l; sumlx = slx2; suml2 = sl22; n_changed += 1`.
       - if `n_changed == 0` break.
     - Store `l_sub[i] = (ls[i] + 4) as u8` (`0..=7`);
       `scales[j] = if suml2 > 0.0 { div(sumlx, suml2) } else { 0.0 }` (error if `scales[j].is_nan()`).
   - Track `(max_abs, max_scale)`: if `|scales[j]| > max_abs` then `(max_abs, max_scale) = (|scales[j]|, scales[j])`.
2. **6-bit signed sub-block scale coding (`scales[12]` + `f16 d`):**
   - `sc_bytes = [0u8; 12]`.
   - If `max_scale != 0.0`:
     - `iscale = div(-32.0, max_scale)`; `d16 = scale16(div(1.0, iscale))`.
     - For `j in 0..16`:
       `l = nearest_int(mul(iscale, scales[j])).clamp(-32, 31) + 32` (`u8` in `0..=63`);
       pack low 4 bits into `sc_bytes[j]` (`j < 8`) or high 4 bits of `sc_bytes[j - 8]` (`j >= 8`),
       and top 2 bits `l >> 4` into `sc_bytes[8 + (j % 4)]` shifted by `2 * (j / 4)`.
   - Else `d16 = 0u16`.
3. **Final quants & super-block packing:**
   - Recompute `big_l` against stored `f16(d16)` and unpacked 6-bit signed scale `s - 32`:
     for `j in 0..16`, `dl = mul(f16_to_f32(d16), (unpacked_s6(j) as i32 - 32) as f32)`;
     if `dl != 0.0`, for `i in 0..16`:
     `big_l[16 * j + i] = (nearest_int(div(x[16 * j + i], dl)).clamp(-4, 3) + 4) as u8` (if `dl == 0.0`,
     `big_l` keeps the sub-block search's `l_sub`).
   - Split `big_l[0..256]` into `hmask[32]` (bit `e / 32` of `hmask[e % 32]` set iff `big_l[e] >= 4`,
     subtracting `4` when set) and `qs[64]` (`2` halves of `128` elements: `qs[32 * h + l]` packs
     2-bit crumbs at `128 * h + 32 * t + l` for `t in 0..4`).
   - Emit `hmask[32]`, `qs[64]`, `sc_bytes[12]`, `d16` (`110` bytes).

### 3.2 Importance-Weighted (`weights == Some(qw)`, `quantize_row_q3_K_impl`)

For each 256-element super-block `(x, qw)`:
1. `sum_x2` over `256` elements with unfused `add(s, mul(v, v))`; `sigma2 = mul(add(sum_x2, sum_x2), 1.0 / 256.0)` (`2 * sum_x2 / 256`, exact).
2. For each sub-block `j in 0..16` (`xs = &x[16*j..16*j+16]`):
   - `w[l] = mul(qw[16 * j + l], sqrt(fma(xs[l], xs[l], sigma2)))` for `l in 0..16`.
   - `sw[j]` = ordered sum of `w[0..16]` via `add(s, v)`.
   - `scales[j] = make_qx(xs, 4, Some(&w), &mut big_l[16 * j..16 * j + 16])` (`n = 16, nmax = 4`).
3. Super-block scale and 16 sub-block 6-bit codes via `make_qx(&scales, 32, Some(&sw), &mut ls_16)`
   (`n = 16, nmax = 32`, producing `ls_16[j] in 0..=63` and `d_block`); `d16 = scale16(d_block)`.
4. Pack `ls_16[0..16]` into `sc_bytes[12]` identically to §3.1, run §3.1 step 3 final-quant
   recomputation against `f16(d16)` and unpacked `(s - 32)`, and pack `(hmask, qs, sc_bytes, d16)`.


## 4. `QuantType` Mixing Rules & 3-D Per-Expert Importance Matrices

Pinned against `llama.cpp` `src/llama-quant.cpp` (source read at `1579b02`, 1.1.1; outputs verified against `llama-quantize` and `libllama`, now 1.2.0 / `7b923e60a`):

1. **Row-length fallbacks (`fallback`):** When `dims[0]` is not a multiple of the target block size, `Q6_K -> Q8_0`, `Q5_K -> Q5_1`, `Q4_K -> Q5_0`, `Q3_K -> Q4_0` (when `dims[0] % 32 == 0`), else `F16`.
2. **Quantisation exclusions (`allows_quantization`):** Tensors with `< 2` effective dimensions (`n_dims < 2`), names not ending in `weight`, or names containing `_norm.weight`, `ffn_gate_inp.weight`, `ffn_gate_inp_shexp.weight`, `ffn_gate_tid2eid.weight`, `ssm_conv1d.weight`, `rope_freqs.weight`, or `mm.a.code_embd` keep their input dense dtype.
3. **K-quant mixing (`llama`, `llama4`, `qwen2`, `qwen3`, `qwen2moe`, `qwen3moe`, `qwen35`, `qwen35moe`):**
   - `output.weight` (or `token_embd.weight` when untied `output.weight` is absent): `Q6_K` (`Q8_0` if `dims[0] % 256 != 0`) for all non-pure targets except `Q8_0` (`Q4_0`, `Q5_0`, `Q5_1`, `Q3_K_S`, `Q3_K_M`, `Q4_K_M`, `Q5_K_S`, `Q5_K_M`, `Q6_K`).
   - When `expert_count == 8`: `AttnK` and `AttnV` (`attn_v`, `attn_qkv`, `attn_qkv_gate`, `attn_kv_b`) promote to `Q8_0` for all non-pure targets except `Q8_0`, and `AttnOut` (`attn_output.weight`) promotes to `Q5_K` for all K-mix targets.
   - Otherwise:
     - `AttnV` (`(i_attn_v, n_attn_v)` in `(layer, name)` visit order): `Q6_K` on `use_more_bits(i_attn_v, n_attn_v)` for `Q4_K_M` / `Q5_K_M` (else `Q5_K` on `is_70b` under `Q4_K_M`); `Q5_K` if `i_attn_v < 2 || is_70b` else `Q4_K` under `Q3_K_M`.
     - `AttnOut`: `Q4_K` under `Q3_K_M`.
     - `FfnDown` (`(idx, n_layer)` where `idx = layer_of(name)` when `expert_count >= 2`, else running `i_ffn_down`): `Q6_K` on `use_more_bits(idx, n_layer)` for `Q4_K_M` / `Q5_K_M`; `Q5_K` if `idx < n_layer / 16` else `Q4_K` under `Q3_K_M`.
4. **3-D MoE importance matrices:** For a 3-D expert tensor `dims = [ne0, ne1, ne2]` (`E = ne2` expert matrices of `ne1` rows of width `ne0`), an imatrix entry of `ne2 * ne0` values (`sum2` shape `[ne0, ne2]`) slices `&weights[m * ne0..(m + 1) * ne0]` for every row of expert `m in 0..ne2` (`row / ne1 == m`).
