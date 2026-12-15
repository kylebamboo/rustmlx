# Floating-point contract

This document is the single source of truth: `reference::ops` implements it, and every kernel must match
the reference built on those primitives. Every rule below was **measured** on Apple M3 Ultra (macOS 27.2.1) and verified bit-identical on Apple M4 Pro (macOS 27.0.1, `docs/fp-baselines/`), by the tests named alongside it.
If any of those tests fail after an OS, Xcode or hardware change, the bit-exactness
guarantees are void until this document has been re-checked.

## Tiers

| Tier | Guarantee | Status |
|---|---|---|
| T0 | Same input, chip and OS → same bits on every run | required for every kernel |
| T1 | Same bits across Apple GPU generations and macOS updates | verified on M3 Ultra & M4 Pro (`docs/fp-baselines/`); re-run `fpcheck --full` on each new chip/OS |
| **T2** | GPU output == `reference` crate output, bit for bit | **the contract for every T2 kernel, library API, and training entry point** |

## Dual-Mode Execution Policy (`ExecMode::Fast` vs `ExecMode::Exact`)

Production inference CLIs (`serve`, `generate`, `bench-prefill`, `bench-decode`, `bench-long`,
`long-context`, `eval-ppl`) default to **`ExecMode::Fast`** (hardware `simdgroup_matrix` 8×8
units on Apple7+ GPUs, `math_mode(fast)`, `fp contract(on)`), while **`--exact`** and **`--t2`**
route identically to **`ExecMode::Exact`** (the bit-exact T2 contract below).

- **Default boundary:** Library APIs (`Array`, `LlamaModel::load`, `Gguf::load_model`,
  `BertModel::load`), all training/calibration entry points (`lora-train`, `dpo-train`,
  `full-train`, `imatrix`), autodiff (`grad::value_and_grad`), and the entire T2 test suite
  stay strictly on **`ExecMode::Exact` (T2)** by default. Autodiff and training refuse `ExecMode::Fast`.
- **Mechanical shader & archive isolation:** All T1 shaders live under
  `crates/kernels/src/msl/fast/` (`prelude_t1.metal`, `dense_matmul_t1.metal`,
  `gguf_policies_t1.metal`, `gguf_mm_t1.metal`, `moe_mm_t1.metal`, `flash_attn_t1.metal`),
  compile with `CompileOptions::fast_t1()` into isolated `.metallib` archives tagged
  `|v3.2-fast-t1-s8|`, and are mechanically barred from T2 sources by
  `crates/policy/tests/t1_isolation.rs` (`t1_t2_msl_isolation`).
- **Measured quality (`Qwen3-8B Q4_K_M`, 1,020 tokens):** `|ΔPPL| = 0.00034`, full-vocab mean
  `KLD = 7.24e-7`, `100.000%` top-1 token match vs `--exact`, with `1.36×–1.56×` GPU prefill speedup.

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

Consequence: a reference op may use **only** `reference::ops::{add, sub, mul, div, sqrt, rsqrt, fma, rint, round}`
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

- The tree shape is part of the op's spec (`reference/src/reduce.rs`). Fixed 256-thread threadgroups,
  32-lane xor butterflies, no atomics, no dependence on device-reported sizes.
- The pipeline cache rejects any device whose `threadExecutionWidth` is not 32.
- One tree (`reference::reduce::tree`, `rx_tg_*`) serves sum, mean, max, argmax and the sums inside
  softmax and the norms.
- **mean** = tree-sum / n. The division is one rounding; n is converted to f32 with RNE on the host.
- **max / argmax are selections.** Values are flushed *by bit manipulation* before any compare, so the
  result never depends on whether the hardware flushes compare operands. NaN propagates (max returns the
  canonical NaN; argmax the first NaN's index). Ties, incl. +0 vs -0, go to +0 (max) or the lowest
  index (argmax). Both combines are commutative and associative: any grouping picks the same element
  (argmax rows > 2048: blocks + a merge). Empty rows: max -inf, mean NaN, argmax an error. `u32` indices.


## Softmax and norms (`reference::norm` ↔ `norm.metal`)

Row-wise fixed-tree softmax, RMSNorm, and two-pass LayerNorm: [fp-contract/ops.md](fp-contract/ops.md).

## Matmul (`reference::linalg` ↔ `matmul.metal`)

Single K-order FMA chain (`dot_chain`) across tiled and `matvec` schedules: [fp-contract/ops.md](fp-contract/ops.md) (opt-in segmented dense split-K: [FP_CONTRACT_DENSE_SPLIT_K.md](FP_CONTRACT_DENSE_SPLIT_K.md)).

## RoPE (`reference::rope` ↔ `rope.metal`)

Host `f64` owned sin/cos tables, scaling schemes, and split-half / interleaved rotations: [FP_CONTRACT_ROPE.md](FP_CONTRACT_ROPE.md) and [fp-contract/ops.md](fp-contract/ops.md).

## bf16/f16 model path

Exact widening on load, `f32` accumulation, and RNE rounding at unfused tensor boundaries: [fp-contract/ops.md](fp-contract/ops.md).

## Attention (`reference::attention` ↔ `attention.metal`)

Exact GQA scaled dot-product attention, causal skip, and bounded decode scratch ([FP_CONTRACT_ATTENTION_SCRATCH.md](FP_CONTRACT_ATTENTION_SCRATCH.md)): [fp-contract/attention.md](fp-contract/attention.md).

## Flash attention (opt-in; `reference::flash_attention` ↔ `flash_attention.metal`)

Online softmax over 32-key blocks and 128-key segments (`AttnImpl::Flash`; window/quantised KV combinations in [FP_CONTRACT_FLASH_KV.md](FP_CONTRACT_FLASH_KV.md)): [fp-contract/attention.md](fp-contract/attention.md).

## Quantised matmul family: f32 weights in the chain, pinned K segments

Pinned `S = 256` (`QSEG`) `f32`-dequantised FMA segment chains folded left-to-right across all MLX affine, GGUF, and MoE gathered matmul kernels: [fp-contract/quant.md](fp-contract/quant.md).

## Quantised matmul (`reference::quant` ↔ `quant.metal`)

MLX-compatible 4/8-bit affine group quantisation, `dequantize`, and host `quantize`: [fp-contract/quant.md](fp-contract/quant.md).

## GGUF quantisation (`reference::gguf` ↔ `gguf.metal`, `gguf_iq2.metal`, `gguf_iq2s.metal`, `gguf_iq3.metal`)

Block layouts, `f32` dequantisation formulas, aligned plane repacking, and `llama.cpp` agreement bounds across `Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q2_K`..`Q6_K`, `IQ4_NL`, `IQ4_XS`, `IQ3_XXS`, `IQ3_S`, `IQ2_XXS`, `IQ2_XS`, and `IQ2_S`: [fp-contract/quant.md](fp-contract/quant.md).

### GGUF quantisation (encoder: `reference::gguf_quant`)

Deterministic `reference::ops` block encoders (plain and `--imatrix`-weighted): [fp-contract/gguf-quantiser.md](fp-contract/gguf-quantiser.md), [FP_CONTRACT_GGUF_QUANT_EXT.md](FP_CONTRACT_GGUF_QUANT_EXT.md), and [FP_CONTRACT_GGUF_QUANT_IQ4_Q2.md](FP_CONTRACT_GGUF_QUANT_IQ4_Q2.md).

## Sign, selection and comparison ops

Bit-exact `neg`, `abs`, `maximum`, `minimum`, `relu`, `clamp`, flushed comparisons, `where`, `take_along_last`, `scatter_add_rows`, `cross_entropy`, and multi-axis reductions: [fp-contract/ops.md](fp-contract/ops.md).

## Fusion (`EvalOptions { fuse }`, on by default)

Connected elementwise region codegen, epilogues/prologues, alias views, and plan caching without changing a single bit: [fp-contract/fusion-autodiff.md](fp-contract/fusion-autodiff.md).

## Autodiff (`rustmlx::grad`)

Deterministic reverse-mode `vjp` / `value_and_grad`, batch-shared weight chains, explicit `SwiGlu` and `exp` VJPs, and `grad_norm`: [fp-contract/fusion-autodiff.md](fp-contract/fusion-autodiff.md).

## LoRA (`rustmlx::lora`)

Sign-preserving `B = 0` adapter graph, `rslora` scaling, Philox Kaiming init, right-padded `batched == single` loss, gradient accumulation, and links to DoRA/LoRA+/IA³/DPO/merge companion contracts: [fp-contract/lora.md](fp-contract/lora.md).

## Sampling (`reference::random`, `reference::sort` ↔ `random.metal`, `sort.metal`; `rustmlx::random`)

Philox-4x32-10 key splitting, uniform/Gumbel-max categorical draw, bitonic `argsort`, `cumsum`, `top_k`/`top_p` nucleus filtering, the extended `llama.cpp`-order stateful sampler chain (penalties, DRY, Mirostat v2, `top_n_sigma`, `typical_p`, `min_p`, XTC), and sign-preserving byte-level Grammar PDA logit masking + Rank 8 forced-token batched fast-forward (`response_format`, JSON Schema, GBNF `grammar`): [fp-contract/sampling.md](fp-contract/sampling.md), [FP_CONTRACT_SAMPLING_EXT.md](FP_CONTRACT_SAMPLING_EXT.md), and [FP_CONTRACT_GRAMMAR_MASK.md](FP_CONTRACT_GRAMMAR_MASK.md).

## Mixture of experts (`reference::moe` ↔ `moe.metal`, `quant.metal`; `rustmlx::moe`)

`f32` router softmax, deterministic `top_k`, ascending-expert-id combine, shared-expert gating, and bucketed/fused MoE schedules: [fp-contract/moe.md](fp-contract/moe.md).

## KV cache modes (`reference::kvcache` ↔ `kvcache.metal`; `rustmlx::kvcache`)

Full, sliding-window + sinks, 8-bit quantised, and 16-bit store-dtype ([FP_CONTRACT_KV_DTYPE.md](FP_CONTRACT_KV_DTYPE.md)) caches and atomic chunked prefill: [fp-contract/kvcache.md](fp-contract/kvcache.md).

## Linear attention (gated delta rule)

Pinned in its own file: [FP_CONTRACT_LINEAR_ATTENTION.md](FP_CONTRACT_LINEAR_ATTENTION.md) (the Qwen3.5
hybrid decoder: `Prim::GatedDeltaRule`, the Gated DeltaNet layer graph, the gated partial-RoPE attention, the
zero-centred norms, and the recurrent states in the KV cache). Its gradient and LoRA on hybrids:
[FP_CONTRACT_LINEAR_ATTENTION_GRAD.md](FP_CONTRACT_LINEAR_ATTENTION_GRAD.md). Qwen4 (`qwen4exp` / `qwen4_moe`)
multi-stream hyper-connections, lightning-indexer sparse attention, and N-gram per-layer embeddings:
[FP_CONTRACT_QWEN4.md](FP_CONTRACT_QWEN4.md). Llama 4 (`llama4` Scout / Maverick) iRoPE schedule and
sigmoid pre-input MoE routing: [FP_CONTRACT_LLAMA4.md](FP_CONTRACT_LLAMA4.md). Inkling 2 (`inkling2` /
`inkling2_loop`) looped MoE, relative-position + dynamic-sink attention, shortconv, and block attention
residuals: [FP_CONTRACT_INKLING2.md](FP_CONTRACT_INKLING2.md). Muse-Glimmer (`muse-glimmer`) 4-norm sandwich,
3:1 SWA + interleaved RoPE / NoPE schedule, pre-`o_proj` attention gate, and scaled softcapped logits / QLoRA:
[FP_CONTRACT_MUSE_GLIMMER.md](FP_CONTRACT_MUSE_GLIMMER.md). Gemma 4 (`gemma4`) owned `tanh`-GeGLU, heterogeneous
5:1 SWA / global `k_eq_v` attention, proportional RoPE, parallel Dense + 128E MoE, and SPM-BPE tokenizer / QLoRA:
[FP_CONTRACT_GEMMA4.md](FP_CONTRACT_GEMMA4.md). Mixtral (`mixtral` / `llama` MoE, incl. legacy split-expert GGUF)
and Phi-4 (`phi3`, fused `qkv_proj`/`gate_up_proj` and fail-closed LongRoPE check):
[FP_CONTRACT_MIXTRAL_PHI4.md](FP_CONTRACT_MIXTRAL_PHI4.md). BERT & `nomic-bert` bidirectional encoders, owned
2-region `erf_f32`/`gelu_erf_f32`, pooling/Matryoshka/L2-norm, and HF/GGUF WordPiece tokenizers:
[FP_CONTRACT_BERT.md](FP_CONTRACT_BERT.md). Causal `Qwen3-Embedding` (`Last`/`Mean` pooling, Matryoshka truncation, L2 norm, `base64` wire encoding) and `Qwen3-Reranker` (`yes`/`no` log-softmax scoring with shared-prefix KV reuse):
[FP_CONTRACT_EMBED_RERANK.md](FP_CONTRACT_EMBED_RERANK.md).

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
  isolated T1 fast path (`crates/kernels/src/msl/fast/`, `ExecMode::Fast`) with its own empirical characterisation, never T2.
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
