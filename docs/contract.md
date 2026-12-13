# The bit-exact contract (summary)

The full specification is [FP_CONTRACT.md](FP_CONTRACT.md). This page is the short version.

## The promise

Every result rustmlx computes, whether logits, sampled tokens, gradients or trained weights, is
**defined bit for bit** by a pure-Rust reference implementation. The GPU (Metal) stream reproduces it
exactly. So:

- GPU and CPU give identical bits;
- every run gives identical bits (training included: losses, gradients, adapter weights);
- fused and unfused evaluation give identical bits.

## How

- **Arithmetic rules:**
  - no fast-math;
  - no compiler contraction of `a*b+c`;
  - flush-to-zero exactly as the hardware does it, measured by `fpcheck`;
  - owned `exp`/`log` instead of Metal's library functions.
- **Fixed orders:**
  - every reduction uses a fixed tree;
  - every dense matmul output is one FMA chain in k order starting from +0;
  - quantised matmuls keep the dequantised weights in f32 and split K into pinned 256-element
    segments (each a chain from +0), folded in segment order: the same for every row count;
  - no atomics and no other split-K.
- **Exact roundings:** values are widened exactly, computed in f32, and rounded once to the storage
  dtype, exactly where the reference rounds.
- **Formats are pinned:** quantisation formats (MLX affine, GGUF Q8_0/Q4_K/Q6_K) have exact
  dequantisation formulas. Sampling, MoE routing, LoRA and autodiff each have their own pinned
  definitions.
- **Every rule is tested:** every kernel has a bit-exact test, and each test is mutation-checked: a
  deliberately wrong kernel must fail it.

## What it does not promise

- **Bit agreement with other engines** (llama.cpp, MLX, PyTorch). They sum in other orders. Agreement
  is measured and reported instead: e.g. PEFT/PyTorch logits (f32 KV store) within 2.3e-7 of the row's largest
  logit, and GGUF dequantisation identical to llama.cpp's f32 output.
- **Identical bits after a documented definition change.** One example: weight gradients of
  batch-shared weights are now summed as one chain over the flattened batch. Each such change is
  recorded in FP_CONTRACT.md.
- **Low-precision compute.** Training and inference arithmetic is f32. A faster bf16 compute path
  would be opt-in, behind a flag, with its own weaker contract, and never the default.

## Checking a machine

`rustmlx::verify_fp_contract()` measures the hardware facts the contract relies on in about a second.
`fpcheck --full` adds exhaustive sweeps and writes a baseline. Run it on any chip or OS without a
committed baseline in `docs/fp-baselines/`.
