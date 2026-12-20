# RoPE contract (`reference::rope` ↔ `rope.metal`; tables and scaling: `rustmlx::rope`)

Part of the floating-point contract ([FP_CONTRACT.md](FP_CONTRACT.md)). RoPE has two parts: the cos/sin
**tables**, computed on the host in f64 and uploaded as input data, and the **rotation**, an f32 kernel mirrored
op for op by `reference::rope::rotate`. GPU == CPU holds at every position by construction: both streams read
the same host tables, and the rotation is the same four products and two sums on both.

## Owned f64 functions

`exp`, `ln` and `sin_cos` below are `reference::rope::{exp_f64, ln_f64, sin_cos_f64}`, written with IEEE
`+ − · /` only (no libm, no fma, every operation rounded to f64 with RNE), so every table is bit-identical on
every IEEE-754 platform and OS. `pow(a, b)` means `exp(b · ln a)`; there is no other `pow`. `floor`/`ceil` are
`reference::rope::{floor_f64, ceil_f64}` (exact, via the 1.5·2^52 rounding trick, for |x| < 2^51). `π` is the
f64 nearest π (`0x400921FB54442D18`), and `2π` is that value doubled (exact). Integers (`i`, `d`, positions,
lengths) convert to f64 exactly.

- `exp`: Cody-Waite reduction by ln 2, Taylor series to degree 17, |x| ≤ 700 (above: +inf, below: +0).
- `ln`: mantissa in [√½, √2), `e·ln2 + 2·atanh(s)`, odd series to s^27.
- `sin_cos`: 4-piece Cody-Waite reduction by π/2 (fdlibm `__ieee754_rem_pio2` constants; `n · PIO2_k` exact for
  n < 2^20), Taylor series on |r| ≤ π/4 to degree 21/20, quadrant select. Defined for
  **|angle| ≤ `SIN_COS_MAX_ARG` = 1.6e6** (NaN beyond); `rope_tables` refuses any table that would need more.

Accuracy (a health metric, not part of the contract; measured against libm in `reference::rope`'s tests and the
table at the end): exp/ln ≤ 1e-14 relative, sin/cos ≤ 1e-12 absolute.

## Inverse frequencies

`d` = the rotary dims (even, ≥ 2), `θ` = `rope_theta`, `j = 0 .. d/2`. Every scheme starts from the default
frequencies, each rounded once per f64 operation in exactly this order:

- **default**: `e_j = exp(−((2j) / d) · ln θ)` (the quotient, its negation, the product and exp each rounded).

The scaling schemes (`rope_scaling` / `rope_parameters` with `rope_type`, or the older `type`) derive `inv_j`
from `e_j`. Each formula is evaluated left to right as written, one f64 rounding per operation:

- **linear** (factor f): `inv_j = e_j / f`.
- **dynamic** (dynamic NTK-aware; factor f, M = `max_position_embeddings`), for a forward whose last position is
  `L − 1` (L = the KV cache length before the call plus the call's tokens; a chunked call counts as one call, so
  chunking never changes it):
  - if `L ≤ M`: `inv_j = e_j` (the default bits);
  - else: `r = ((f · L) / M) − (f − 1)`, `θ' = θ · exp((d / (d − 2)) · ln r)`,
    `inv_j = exp(−((2j) / d) · ln θ')`. Needs d > 2.
  - The frequencies are a function of L, as in HF (`dynamic_rope_update`) and mlx-lm (`DynamicNTKScalingRoPE`):
    keys already in the cache keep the rotation they were written with, and a forward with a different L gives
    different bits. HF keeps the largest L seen so far in module state; here L is per call (as mlx-lm), which is
    the same within one growing generation. So once L > M, the identities that rest on "a position's table row
    does not depend on the call" (prefill + decode == one prefill, the padded batch == the unpadded rows,
    FP_CONTRACT.md) no longer hold; chunked == one-shot prefill still does.
- **llama3** (factor f, `low_freq_factor` lo, `high_freq_factor` hi, `original_max_position_embeddings` L0):
  `w_lo = L0 / lo`, `w_hi = L0 / hi`, `λ_j = 2π / e_j`; then
  - `λ_j < w_hi`: `inv_j = e_j`;
  - else `λ_j > w_lo`: `inv_j = e_j / f`;
  - else: `s = ((L0 / λ_j) − lo) / (hi − lo)`, `inv_j = (((1 − s) · e_j) / f) + (s · e_j)`.
  Needs hi > lo.
- **yarn** (factor f, L0, `beta_fast` bf, `beta_slow` bs, `truncate`):
  - `c(b) = (d · ln(L0 / ((b · 2) · π))) / (2 · ln θ)`; `lo = c(bf)`, `hi = c(bs)`; with `truncate` (the default)
    `lo = floor(lo)`, `hi = ceil(hi)`; then `lo = max(lo, 0)`, `hi = min(hi, d − 1)`; if `lo == hi`,
    `hi = hi + 0.001`.
  - `ramp_j = min(max((j − lo) / (hi − lo), 0), 1)`, `x_j = 1 − ramp_j`.
  - `inv_j = ((e_j / f) · (1 − x_j)) + (e_j · x_j)`.
  - **Attention factor** `a`: `attention_factor` if given; else, if `mscale` and `mscale_all_dim` are both given
    and non-zero, `g(f, mscale) / g(f, mscale_all_dim)`; else `g(f, 1)`; with `g(s, m) = 1` for s ≤ 1, else
    `((0.1 · m) · ln s) + 1`. It is applied **in the tables** (below), as HF multiplies cos and sin by
    `attention_scaling` and mlx-lm multiplies the rotated features by `mscale`: q and k are both scaled, so the
    logits from the rotated features are scaled by a² and the pass-through features (partial RoPE) are not.
    The attention's own `scale` (`head_dim^-0.5`) is unchanged.

Every other scheme gives `a = 1`.

**Config resolution** (`rustmlx::rope::scaling_from_config`, on the text config): the scaling object is
`rope_parameters` if present and not null, else `rope_scaling` (they must not disagree on the type if both are
present); its type is `rope_type`, else `type`, else `default`. `default` is the identity (multimodal
`mrope_section`s with type `default` reduce to it for text). Any other type, including the legacy
`"type": "mrope"`, is a load error naming it, never ignored.
Required keys: `factor` (every scheme; yarn: if null, `max_position_embeddings / L0`), and for llama3
`low_freq_factor`, `high_freq_factor` and L0. L0 is the scaling object's `original_max_position_embeddings`,
else the text config's (both present and different is an error); for yarn only, else `max_position_embeddings`.
(HF also falls back to `max_position_embeddings` for llama3, but then warns that L0 must be below it: Llama 3.1
with L0 = 131072 instead of 8192 is a different model, so a missing L0 is an error here.) yarn's `beta_fast` /
`beta_slow` default to 32 / 1 when absent, null or 0 (HF's `or`); a negative beta is an error (HF raises, from
the ln of a negative). Every value must be finite, factors > 0, L0 and M ≥ 1.

## Rotary dims

`rd = head_dim · partial_rotary_factor` (f64 product). The factor is the config's value if it sets one (null
counts as absent), else the default of its `model_type` (the text config's, else the top level's, as in VL
wrapper configs) in `rope::DEFAULT_PARTIAL_FACTORS` (data only: 1 for every dense architecture we load, 0.25
for Qwen3.5), else a load error naming the type (checked before the rest of the config); a policy test requires
an entry for every model type a loader names. `rd` must be an exact integer (no truncation: HF's `int()` would
silently drop a fraction), even, and `2 ≤ rd ≤ head_dim`; anything else is a load error.
`rustmlx::rope::rotary_dim` is the one validator; the dense loader calls it (a dense model must then have
`rd == head_dim`, as the GGUF loader requires), and so does the hybrid (Qwen3.5) loader.

## Tables

For positions `p = offset .. offset + t` and `j < d/2`, with `s_pos` the position scale of `rope_tables`
(1 for every config-driven scheme) and `a` the attention factor:

- `angle = (p · s_pos) · inv_j`; `(sn, cs) = sin_cos(angle)`;
- `cos[p, j] = flush(f32(a · cs))`, `sin[p, j] = flush(f32(a · sn))`: the f64 product, one rounding to f32
  (RNE), then a flush of f32 subnormals to signed zero (the GPU's operand DAZ). With a = 1 the product is
  exact, so the unscaled tables are unchanged by the attention factor.
- Range: every table is checked before it is computed: `max_j |(p_last · s_pos) · inv_j| ≤ 1.6e6`, inv_j
  finite and > 0, else an error. Positions are u32, but the contract stops at |angle| = 1.6e6 (with inv_0 = 1,
  positions up to 1.6M).

## Rotation (GPU-mirrored)

`y1 = x1·c − x2·s`, `y2 = x2·c + x1·s`, each product rounded separately (no fma). Pairs are `(i, i + d/2)`
(split-half) or `(2i, 2i + 1)` (traditional). Features at index ≥ d pass through (load, then store).
The backward is the same op with `−sin` (a rotation by −angle, scaled by a when a ≠ 1: still the transpose).

## Fusion (`fuse::rope`)

RoPE may be a member of a fused region (FP_CONTRACT.md "Fusion"); the bits are the unfused graph's. Element i
of the rotation reads its own input as any member does (the stored bits of its producer) and its partner's input
from the rope's **chain**: the in-region ancestors of its input, recomputed at the partner index with the same
ops and roundings. Where the chain reaches an RMSNorm head (q/k-norm + RoPE: `rope(transpose(R(rms_norm(x, w))))`,
with or without the f32 norm between casts), the head's stored output at the partner is the norm body's `at(gi)`:
`R((x · r) · w)` with the row's own r, the expression of the body's store (`rx_rms_norm_out`). So RoPE always
reads the rounded normed value of itself and of its partner, as the separate kernels do. Then the rotation above,
op for op (rope.metal's sequence, the tables read from the same device buffers). A rope joins:
- a region without a head, or an RMSNorm-headed region's epilogue (never a prologue, a matmul or a reduction);
- if its chain reaches the norm, only when the norm row length is a multiple of the rope row length (a pair then
  never leaves the norm row whose r is in hand);
- with no other rope in its chain (no recursion).

In decode (T = 1), and in prefill with one head (H = 1, e.g. an MQA k), the `[1, T, H, D] → [1, H, T, D]`
transpose moves a size-1 axis: an alias view, so q/k-norm + RoPE is one dispatch per tensor. In prefill with
H > 1 the transpose is a copy, and RoPE fuses with that copy instead.

## GGUF and architecture-specific variants

The tables and the rotation above are shared; these loaders choose the pair layout and adjust the
inverse frequencies themselves:
- **Interleaved pairs (`traditional = true`).** `llama` GGUF files store `attn_q` / `attn_k` rows in
  interleaved order and are un-permuted on load to split-half ([FP_CONTRACT_MIXTRAL_PHI4.md](FP_CONTRACT_MIXTRAL_PHI4.md) §1).
  Three architectures keep the interleaved order and rotate pairs `(2i, 2i + 1)`: `llama4` on its
  chunked RoPE layers ([FP_CONTRACT_LLAMA4.md](FP_CONTRACT_LLAMA4.md) §1.2; its NoPE layers skip RoPE),
  `muse-glimmer` on its SWA layers ([FP_CONTRACT_MUSE_GLIMMER.md](FP_CONTRACT_MUSE_GLIMMER.md) §1.1;
  global layers are NoPE), and the MLA decoders (`deepseek2` family, the `qk_rope_head_dim` part).
- **Per-frequency divisors (`rope_freqs.weight`, F32 `[rotary_dim / 2]`).** Each f64 inverse frequency
  is divided by `f64(rope_freqs[j])` before the tables are built: `llama4` on every RoPE layer
  ([FP_CONTRACT_LLAMA4.md](FP_CONTRACT_LLAMA4.md) §1.1; entries must be finite and > 0), and `gemma4`
  on its global layers only, split-half, with `+inf` mapping the frequency to `0.0`
  ([FP_CONTRACT_GEMMA4.md](FP_CONTRACT_GEMMA4.md) §2.3 step 4; a per-layer `rope_freqs` on an SWA layer
  is refused).
  A plain `llama` GGUF (Llama 3.1+, written by our converter or `convert_hf_to_gguf.py`) with a global
  `rope_freqs.weight` and no other scaling loads it as `Scaling::FreqDivisors` (split-half; entries
  finite and > 0; per-layer or long/short factors, or another scaling on top, are refused). It runs in
  every table site: forward, batch decode, KV shift, imatrix and taps. The divisors are the
  converter's f32 factors, not HF's f64 llama3 formula. The smoothed-band inverse frequencies
  therefore differ from a safetensors load by up to ~5e-7 relative. Logits match a safetensors load
  bit for bit only when that load is given the same divisors
  (`tests/hf_to_gguf.rs::llama31_gguf_loads_with_rope_freqs`).
- **Separate bases.** `gemma4` and `muse-glimmer` read `rope.freq_base_swa` for their SWA layers.

## Evidence

- `rustmlx/tests/rope.rs`: rotation GPU == CPU == `reference::rope::rotate` in f32/f16/bf16, both layouts,
  partial rotary, position offsets.
- `rustmlx/tests/fusion_rope.rs`: fused == unfused == CPU for q/k-norm + RoPE (both norm styles, both pair
  layouts, rotary dims 2, d/4, d/2, d, odd head counts, GQA, NaN/inf/subnormal/±0/huge/tiny activations,
  weights and tables), RoPE in headless regions (input computed in the region or read from an external, T > 1,
  batch dims), the refusals (norm row not a multiple of the rope row; prefill), and decoder graphs in which the
  fused kernels appear exactly where the pattern is. Mutants: MATMUL_TUNING.md "q/k-norm + RoPE and SwiGLU".
- `rustmlx/tests/rope_scaling.rs`: for every scheme (with real and non-dyadic parameters, so that every
  reordering inside a formula shows), the f64 `inv_j` bits and the uploaded GPU and CPU tables == an
  independent re-derivation of the formulas above, bit for bit; the rotation with scaled tables GPU == CPU at
  positions 0, 1M and 1.6M − 4; tables past the range are an error (up to `u32::MAX`). Mutations caught:
  reassociating the yarn blend, the llama3 smoothing and the dynamic exponent, dropping the `lo == hi` guard,
  rounding the attention factor to f32 before the product. Config resolution and rotary dims: every bad input
  is an error. `rustmlx/tests/model.rs` `scaled_rope_models`: each scheme in a model, GPU == CPU, and chunked
  prefill == one call (caught when a chunk reads its own L for dynamic NTK).
- Agreement with HF (`scripts/rope_hf_reference.py`, a throwaway venv with torch 2.15 + transformers 5.27,
  fixture `rustmlx/tests/fixtures/rope_hf.json`; 10 cases: linear, dynamic ×2, llama3 (3.1 8B, 3.2 1B), yarn
  (Qwen3 ×4, an mscale pair, untruncated with an explicit factor, partial rotary), default partial):
  `inv_j` vs HF's formulas evaluated in f64: max relative error 2.5e-15; vs HF as shipped (f32): 3.2e-7
  (llama3; ≤ 1.3e-7 for the others); attention factor: equal. Tables vs HF's f32 tables at positions up to
  32767: within 4·ε_f32·(1 + angle) (max 0.49 of that bound, max abs 1.4e-3, which is HF's f32 angle rounding).

## Accuracy by position (health metric, not a gate)

Measured on the default tables (d = 128, θ = 1e4 / 1e6 / 1e7) at random positions per band; "exact" is
200-bit mpmath. Owned `sin_cos` on the same f64 angle: ≤ 2.6, 2.75, 2.8 f64 ulp in the bands starting at 0,
131072 and 1048576 (libm: ≤ 0.75), and identical to libm after rounding to f32 in all of 9.2M entries. The
whole table (angle `p · e_j` in f64, then sin_cos, then f32) against the correctly rounded f32 of the exact
`sin/cos(p · θ^(−2j/d))`:

| positions | max abs error | entries ≠ correctly rounded f32 (of 6600) | max ulp |
|---|---|---|---|
| 0 – 4k | 3.0e-8 | 0 | 0 |
| 4k – 32k | 3.0e-8 | 0 | 0 |
| 32k – 128k | 3.0e-8 | 2 | 1 |
| 128k – 256k | 3.0e-8 | 0 | 0 |
| 256k – 1M | 3.0e-8 | 1 | 1 |
| 1M – 1.6M | 3.0e-8 | 3 | 2 |

The absolute error stays at half an f32 ulp of 1 everywhere: the f64 angle's error (≤ ~1e-9 rad at 1.6M) only
shows on entries near a zero of sin or cos, where it is a few ulps of a tiny value. No fix is needed inside the
range. The range itself (positions × max inv_j ≤ 1.6e6) is the limit: the 4-piece π/2 reduction needs the
quadrant count n < 2^20. No supported model needs more (the largest local `max_position_embeddings` is
262144; YaRN ×4 on it gives 1M). Going further (u32 positions reach 4.3e9) is a contract change; options:
(a) a second Cody-Waite split whose pieces have about 21 significant bits, so that `n · piece` is exact for
n < 2^32 (about five pieces for the same accuracy), used only above 1.6e6 so that every existing table keeps
its bits; (b) Payne-Hanek reduction above 1.6e6 (exact for any f64, more code and a 2/π bit table);
(c) reducing the position first (`p mod` an integer period) is not exact and changes bits, so it is not an
option. (a) is the smallest change.
