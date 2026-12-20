# The bit-exact contract (summary)

The full specification is [FP_CONTRACT.md](FP_CONTRACT.md). This page is the short version.

## Tiers

As defined in [FP_CONTRACT.md](FP_CONTRACT.md) ("Tiers"):

| Tier | Guarantee |
|---|---|
| T0 | Same input, chip and OS → same bits on every run (required for every kernel). Host-only code (GGUF quantiser, `f64` Procrustes and refusal-direction fits) is T0 across machines: `reference::ops` and plain `f64` `+ − · /` only, no FMA, no libm |
| T1 | Same bits across Apple GPU generations and macOS updates (verified on M3 Ultra & M4 Pro, `docs/fp-baselines/`) |
| **T2** | GPU output == `reference` crate output, bit for bit (every T2 kernel, library API and training entry point) |
| T3 | Within a stated tolerance of an independent approximation (gradients vs central finite differences; sampler statistics); only alongside T2 |

Separately, the fast inference path (`ExecMode::Fast`, shaders under
`crates/kernels/src/msl/fast/`, file and archive names tagged `t1`) is *not* T2: it is
deterministic for a given chip and OS but not equal to the reference (see "Execution modes" below).

## The promise

Under `ExecMode::Exact` (T2), every result rustmlx computes, whether logits, sampled tokens,
gradients or trained weights, is **defined bit for bit** by a pure-Rust reference implementation.
The GPU (Metal) stream reproduces it exactly. So:

- GPU and CPU give identical bits;
- every run gives identical bits (training included: losses, gradients, adapter weights);
- fused and unfused evaluation give identical bits.

## Execution modes

- **`ExecMode::Exact` (T2)** is the default of the library (`LlamaModel`, `Gguf::load_model`,
  `BertModel`), of training and calibration (`lora-train`, `dpo-train`, `full-train`, `imatrix`),
  of `steer` and `abliterate`, of autodiff and of the test suite. Autodiff and training refuse
  `ExecMode::Fast`; `--cpu` always runs exact.
- **`ExecMode::Fast`** is the default of the inference CLIs `generate`, `serve`, `eval-ppl`,
  `long-context`, `bench-decode`, `bench-prefill` and `bench-long`: hardware `simdgroup_matrix`
  dense / GGUF / MoE / flash-attention kernels whose accumulation order is undocumented, plus
  split-K decode kernels (MLA, QSA, flash decode). Pass `--exact` or `--t2` for T2. Its quality is
  measured, not pinned (Qwen3-8B Q4_K_M: `|ΔPPL| = 0.00034`, KLD `7.24e-7`, 100% top-1 vs `--exact`).

## How (T2)

- **Arithmetic rules:**
  - no fast-math (`mathMode = Safe`, precise math functions);
  - no compiler contraction of `a*b+c` (`#pragma METAL fp contract(off)`);
  - flush-to-zero exactly as the hardware does it (tininess before rounding), measured by `fpcheck`;
  - owned `exp`/`log` instead of Metal's library functions.
- **Fixed orders:**
  - every reduction uses a fixed tree;
  - by default (`MatmulImpl::Exact`) every dense matmul output is one FMA chain in k order starting
    from +0;
  - quantised matmuls keep the dequantised weights in f32 and split K into pinned 256-element
    segments (each a chain from +0), folded in segment order: the same for every row count;
  - the opt-in `--matmul split-k` (`MatmulImpl::SplitK`) gives dense matmuls the same pinned
    256-element segments ([FP_CONTRACT_DENSE_SPLIT_K.md](FP_CONTRACT_DENSE_SPLIT_K.md)); it is a
    different, also T2, definition, so its bits differ from the default's;
  - no floating-point atomics (the only atomics are integer histogram counters in Qwen4's QSA
    top-k selection, whose result does not depend on order).
- **Exact roundings:** values are widened exactly, computed in f32, and rounded once to the storage
  dtype, exactly where the reference rounds.
- **Formats are pinned:** every supported quantisation format has an exact `f32` dequantisation
  formula: MLX affine 4/8-bit, and GGUF `Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q2_K`..`Q6_K`,
  `IQ4_NL`, `IQ4_XS`, `IQ3_XXS`, `IQ3_S`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ1_S`, `IQ1_M`, `TQ1_0`,
  `TQ2_0`, `MXFP4`, `NVFP4`, `Q1_0`, `Q2_0` and `PTQ1_0` ([fp-contract/quant.md](fp-contract/quant.md)). Sampling, MoE routing, LoRA
  and autodiff each have their own pinned definitions.
- **Every rule is tested:** every kernel has a bit-exact test against its reference twin, and every
  new arithmetic kernel gets a non-equivalent mutation check: a deliberately wrong kernel (an extra
  `fma`, a reassociation, a reordered loop) must fail it ([MUTATION.md](MUTATION.md)).

## What it does not promise

- **Bit agreement with other engines** (llama.cpp, MLX, PyTorch). They sum in other orders. Agreement
  is measured and reported instead: e.g. PyTorch / PEFT logits (f32 KV store) within about 2.4e-7 of
  the row's largest logit ([LORA_INTEROP.md](LORA_INTEROP.md)), and GGUF dequantisation identical
  to llama.cpp's f32 output.
- **Identical bits after a documented definition change.** One example: weight gradients of
  batch-shared weights are now summed as one chain over the flattened batch. Each such change is
  recorded in FP_CONTRACT.md.
- **Bits of the fast path.** `ExecMode::Fast` results depend on the hardware's undocumented
  `simdgroup_matrix` order; they are characterised empirically, never T2.
- **Full-precision compute on the fast path.** Training and T2 inference arithmetic is f32 (16-bit
  weights and KV are widened exactly). The fast path compiles with fast math and contraction on,
  and several of its `simdgroup_matrix` kernels use `half` (f16) operand tiles; it is the default
  only in the inference CLIs listed above, and `--exact` / `--t2` turns it off.

## Checking a machine

`rustmlx::verify_fp_contract()` measures the hardware facts the contract relies on (flush-to-zero
with tininess before rounding, correctly rounded `+ - * / sqrt rsqrt fma`, no contraction, the
f32 → f16 conversion, the owned `exp`/`log` on all f16/bf16 inputs) in about a second, and returns
`Error::Unsupported` naming any failed check. The exhaustive sweeps run with

```
cargo run --release -p kernels --bin fpcheck -- --full   # [--out-dir DIR]
```

which writes `docs/fp-baselines/<gpu>__macos-<version>-<build>.txt` and exits non-zero if the
contract does not hold. Run it on any chip or OS without a committed baseline in `docs/fp-baselines/`.
