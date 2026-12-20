# Mutation testing: the quantised matmul family's merge step

The quantised matmul family (FP_CONTRACT.md "Quantised matmul family") splits K into pinned
256-element segments, each an FMA chain from +0, and merges the partials with a **sequential left
fold in ascending segment order**, rounded once at the store. The merge step lives in two shared
kernel functions: `rx_qmv_row` (quant.metal, the decode matrix-vector schedule) and `rx_mm_tiles`
with segments (matmul.metal, every quantised prefill path). Every consumer goes through them:
MLX-affine `quantized_matmul`, `gguf_matmul` (every GGUF format) and the MoE `gather_qmatmul`.

`crates/rustmlx/tests/qmm_mutants.rs` is the regression gate: a kill matrix with one cell per
(mutant, consumer, schedule), run by `make check`. Measured on an M3 Ultra: about 2 s once the
OS shader cache holds the six mutant libraries, and about 20 s on the first run after an MSL or OS
change, which compiles them (about 2.5 s each) and their pipelines. `make mutants` prints the
matrix.

## How a mutant is injected

**Design: `#if` branches in the shipped MSL, selected by a test-only context.** The fold lines of
`rx_qmv_row` and `rx_mm_tiles` are wrapped in `#if RX_MUTANT == n` branches. matmul.metal sets
`#define RX_MUTANT 0` (the definition) unless it is already defined, and the preprocessor drops
every other branch, so the normal library is the unmutated code. A test builds a mutant with
`kernels::Context::new_fold_mutant(n)`, which compiles the family's sources (its kernels, what
they build on, and the elementwise casts and copies) with `#define RX_MUTANT n` prepended. It then
evaluates a fresh graph on it with `rustmlx::eval_with_fold_mutant(&ctx, roots)`.
Both are `#[doc(hidden)]`.

Why `#if` branches rather than rewriting the source text in a test hook:
- each mutant is written once, next to the line it mutates, in the one function that every format
  shares, so one switch reaches the affine, GGUF and MoE kernels alike;
- every mutant build compiles against the real code, so a refactor of the fold cannot leave a
  mutant silently testing nothing: it either still compiles or fails loudly;
- the hook takes only an integer, so it cannot inject arbitrary code.

**Isolation.** No global state is added. A mutant context is a separate `kernels::Context` with
its own queue, library and pipeline cache, so the process context and its pipelines are never
touched. The process context comes from `Context::new`, which never defines `RX_MUTANT`.
`eval_with_fold_mutant` refuses any context whose `fold_mutant()` is 0 and evaluates unfused,
so the plan cache and the fused-kernel cache are not touched. The policy test
`fold_mutant_hooks_are_test_only` fails if:
- `RX_MUTANT` appears in Rust outside the kernels hook;
- any non-test code calls either hook;
- the MSL defines `RX_MUTANT` to anything but the single default 0.

## Mutants

| | Mutant | `rx_qmv_row` (decode) | `rx_mm_tiles` (prefill) |
|---|---|---|---|
| M1 | fold reversed | within each round of up to 8 segments | no form: a streaming fold sees the partials in order; reversing needs every partial buffered (the build gives the definition's bits, which the matrix checks) |
| M2 | pairwise, `tot + (p_2i + p_2i+1)` (the balanced tree for 4 segments) | yes | yes (one held partial) |
| M3 | segment 1 dropped | yes | yes |
| M4 | segments 1 and 2 swapped, `((p0 + p2) + p1) + p3` | yes | yes (one held partial) |
| M5 | running fold rounded to the activation dtype after every add | yes | yes |
| M6 | a segment chain not restarted at +0 | a lane's chain continues from its segment of the previous round | a thread's chain continues across the boundary |

The MoE decode gate + up kernel (`gather_gguf_qmatvec_swiglu`) runs two folds through
`rx_qmv_rows`, the same code as `rx_qmv_row`. `fold_mutants_reach_the_fused_gate_up` checks
that under every mutant its bits equal SwiGLU of the mutated `gather_gguf_qmatvec` outputs, so
it inherits the `GgufMoe x Decode` cells, and that every mutant changes them on its inputs.

**Equivalent mutants** (same bits on every input; not live, so not in the matrix):
- commuting the operands of one fold `add` (`tot = acc + tot`): IEEE addition is commutative;
- starting the fold at `-0` instead of `p_0`: `-0` is the identity of `add` for every value that is
  not subnormal, and a chain result never is (FTZ);
- any reordering of exactly 2 segments, and a swap of the first two, `(-0 + p1) + p0 == p0 + p1`.
  That is why M4 swaps segments 1 and 2.

Some mutants are only live on some inputs. M5 is the identity for f32 activations. M6 in decode
needs more than 8 segments (two rounds). M1 to M4 need at least 3 segments.

**The reference side** is not in the matrix. A `seg_dot` that folds in another order fails the
matrix's own `reference == host model of the definition` assertion on every order-sensitive input,
and `reference::linalg`'s unit test `seg_dot_segments_and_fold`. Verified once (2026-12) by
rewriting `seg_dot` to fold in descending segment order: the unit test failed (after a partials
`1e8, -1e8, 4` case was added; before that it passed), and so did every cell function of
`qmm_mutants.rs` ("the reference != the host model"), `quant.rs`, `gguf_quant` and `moe_ops.rs`
(GPU != CPU).

## Inputs and the equivalent-mutant filter

On every input the test checks that the CPU stream (the reference) equals a host model of the
definition, and that the definition's GPU bits pass the consumer suites' comparisons: GPU == the
CPU stream (`on_both`), and == `support/qmm.rs`'s host oracle and its unfused graph evaluated on the
CPU (`check_def`; per expert for MoE, which is what `moe_ops.rs`'s per-row reference computes).
Each cell then proves three things:
- **(a) the input is order-sensitive.** The host model with the **mutated** fold differs from the
  definition on at least one input of the cell, else the cell **fails**: the data is too weak to
  see that mutant (the equivalent-mutant filter);
- **(b) the injected GPU mutant computes the mutated function**: its bits equal the mutated model
  on every input;
- **(c) the suites' comparisons catch it**: on every order-sensitive input, each of those three
  comparisons, run on the mutant's bits, reports a mismatch.

(a) and (b), with `reference == model`, already imply that the GPU-vs-CPU comparison fails. The
oracle and the unfused graph are separate implementations, so (c) is a real check for them.

Inputs:
- K = 1024 and 2560 (4 and 10 segments; 10 means two decode rounds), plus 800 where the format
  allows it (a 32-element tail segment);
- f32 and bf16 activations;
- n = 40 columns;
- decode with 2 rows (MoE: 2 tokens x 2 slots);
- prefill with 40 rows (32x64 tiles) and, at K = 1024 in f32, 200 rows (64x64 tiles). For MoE the
  second case is 160 tokens x 2 slots over 3 experts: about 213 rows per expert, above
  `GATHER_SMALL_ROWS_PER_EXPERT`, so the bucketed path takes its 64-row tiles.

By s mod 4, segment s has magnitude 2^20, 1, the exact negation of segment s - 2 (same weights,
negated x), or 2^-8. The left fold then cancels the large partials exactly and keeps the 2^-8 one,
which a different order loses next to a large partial. So reversal, the pairwise tree, the swap,
the drop and an intermediate bf16 rounding all change the output by far more than one ulp.

## Kill matrix

In every cell, (b) holds on every input, and on every order-sensitive input all three suite
comparisons report the mismatch (`qmm_mutants.rs::run_consumer`). An entry reads caught /
order-sensitive inputs (of all inputs); "—" means the mutant has no form on that schedule, and the
cell asserts that the mutant build gives the definition's bits.

| Mutant | Affine dec | Affine pre | Q8_0 dec | Q8_0 pre | Q4_K dec | Q4_K pre | Q6_K dec | Q6_K pre | MoE dec | MoE pre |
|---|---|---|---|---|---|---|---|---|---|---|
| M1 reversed | 5/5 (6) | — | 5/5 (6) | — | 3/3 (4) | — | 3/3 (4) | — | 5/5 (6) | — |
| M2 pairwise | 5/5 (6) | 6/6 (7) | 5/5 (6) | 6/6 (7) | 3/3 (4) | 4/4 (5) | 3/3 (4) | 4/4 (5) | 5/5 (6) | 6/6 (7) |
| M3 dropped | 5/5 (6) | 7/7 (7) | 5/5 (6) | 7/7 (7) | 3/3 (4) | 4/4 (5) | 3/3 (4) | 5/5 (5) | 5/5 (6) | 7/7 (7) |
| M4 swapped | 5/5 (6) | 6/6 (7) | 5/5 (6) | 6/6 (7) | 3/3 (4) | 4/4 (5) | 3/3 (4) | 4/4 (5) | 5/5 (6) | 7/7 (7) |
| M5 rounded | 3/3 (6) | 3/3 (7) | 3/3 (6) | 3/3 (7) | 2/2 (4) | 2/2 (5) | 2/2 (4) | 2/2 (5) | 3/3 (6) | 3/3 (7) |
| M6 no restart | 2/2 (6) | 7/7 (7) | 2/2 (6) | 7/7 (7) | 2/2 (4) | 5/5 (5) | 2/2 (4) | 5/5 (5) | 2/2 (6) | 7/7 (7) |

Rates over live cells (a cell is live when the mutant has a form on that schedule):

| Operator family | Live cells | Caught | Rate | No form |
|---|---|---|---|---|
| MLX affine `quantized_matmul` | 11 | 11 | 100% | 1 (M1 prefill) |
| GGUF `gguf_matmul` (Q8_0, Q4_K, Q6_K) | 33 | 33 | 100% | 3 (M1 prefill) |
| MoE `gather_qmatmul` | 11 | 11 | 100% | 1 (M1 prefill) |
| GGUF MoE `gather_gguf_matmul` (Q8_0 experts) | 11 | 11 | 100% | 1 (M1 prefill) |
| All | 66 | 66 | 100% | 6 |

The GGUF MoE column (`GgufMoe`, the same cases as MoE over Q8_0 experts [3, 40, K], K = 1024, 800,
2560): decode M1 5/5 (6), M2 5/5 (6), M3 5/5 (6), M4 5/5 (6), M5 3/3 (6), M6 2/2 (6); prefill M1 —,
M2 6/6 (7), M3 7/7 (7), M4 6/6 (7), M5 3/3 (7), M6 7/7 (7).

Adding a consumer path means adding its rows to `MATRIX`. `matrix_covers_the_family_and_every_cell`
checks that every (mutant, consumer) has exactly one row, and that every op or kernel name in the
consumers paragraph of FP_CONTRACT's "Quantised matmul family" section maps to killed cells. A new
name there fails the test until it is added.

The existing suites, for comparison, measured by compiling the *whole* library with
`#define RX_MUTANT n` (both schedules at once) and running `tests/quant.rs`, `gguf_quant.rs` and
`moe_ops.rs`:
- M1 to M6 all fail `fused_qmatmul_equals_unfused_and_dequantize_matches_oracle` (through "GPU and
  CPU streams differ"), `gathered_quantized_matmul_equals_per_row_quantized_matmul` and
  `gguf_matmul_equals_unfused_on_both_streams`;
- M2 to M6 also fail `tiled_qmatmul_edges_both_configurations`;
- M3 and M6 also fail `gguf_matmul_batched_and_strided_inputs`.

Those suites carry no cell structure and no proof of order sensitivity, so a weaker data change
could hide a mutant again. The matrix is the gate.

## Other contract-violating mutants

These need more than a fold define. They are covered elsewhere:
- **Contraction on.** Removing `#pragma METAL fp contract(off)` from the prelude fails the policy
  test `msl_uses_owned_transcendentals_and_contract_pragmas`. Its behaviour is covered by
  `fp_probe::contraction_is_off`, which `make check` runs. Measured (2026-12, M3 Ultra): with the
  pragma flipped to `contract(fast)`, `contraction_is_off` fails, but no test of the quantised family
  changes a bit, because the family has no contractible `a*b + c`: every product is an explicit
  `fma` and the fold is plain adds. Compiler flags (fast math, `-ffp-contract=fast`, other
  `CompileOptions`) are not source and are covered by `CompileOptions::bit_exact()` and
  `make fpcheck` / `fpcheck --full`.
- **A Metal library `exp` instead of the owned one.** The policy test bans library
  transcendentals in MSL source, so this mutant cannot be written without failing `make check`. The
  quantised family calls no transcendental.
- **A flush skipped.** The quantised family has no software flush: FTZ/DAZ come from the hardware
  `fma`/`add`, measured by `fp_probe::ftz_tininess_is_detected_before_rounding` and
  `arithmetic_matches_reference_ops`, and by fpcheck. The software bit-flushes (max, argmax, top-k
  comparisons) are covered by those ops' own suites.

## GGUF MoE and Qwen3.5 GGUF loading (hand-applied mutants)

Applied one at a time to the source (a script swaps one string, runs `cargo test --release
--test gguf_moe`, restores the file). Every one fails at least the named test:

| Mutant | Caught by |
|---|---|
| `gather_gguf_qmatvec`: expert stride `e * (N - 1)` | `ops::gathered_gguf_matmul_equals_per_row_gguf_matmul` |
| `gather_gguf_qmatvec`: expert offset `e * N + 1` | the same |
| `gather_gguf_qmatmul`: expert stride `e * (N - 1)` | the same |
| `gather_gguf_qmatmul`: no expert offset | the same |
| CPU stream: expert row stride `N - 1` | the ops tests and `moe_models::*` |
| `ffn_gate_exps` / `ffn_up_exps` planes swapped | `moe_models::qwen3moe_gguf_equals_safetensors`, `qwen2moe_*`, `quantised_experts_*` |
| `ffn_gate_shexp` mapped to the shared up projection | `moe_models::qwen2moe_gguf_with_shared_expert_equals_safetensors` |
| qwen3moe renormalisation default off | `moe_models::qwen3moe_gguf_equals_safetensors` |
| `ssm_a` read as `A_log` (-exp applied again) | `hybrid_models::qwen35_bf16_gguf_equals_safetensors`, `qwen35_q8_0_*` |
| conv taps reversed | the same |
| conv v channels not un-tiled | the same |
| value-head un-tiling inverted (needs Hv/Hk > 2: with 2 the order is its own inverse) | the same |
| zero-centred norms: + 1 applied again | the same |
| norms rounded to the activation dtype | `hybrid_models::qwen35_bf16_gguf_equals_safetensors` |
| a block-quantised `ssm_out`'s input not tiled | `hybrid_models::qwen35_q8_0_gguf_gpu_equals_cpu_and_tracks_the_checkpoint` |
| the input tiled on every linear layer once any `ssm_out` is block-quantised (a file-wide flag) | `hybrid_models::qwen35_mixed_quantised_and_float_ssm_out` |
| `rope.dimension_count` through the factor `rd / hd` (refuses hd 112 / rd 58, hd 120 / rd 62) | `hybrid_models::qwen35_rope_dimension_count_is_used_as_stored` |
| an odd `rope.dimension_count` accepted | the same |
| `rope.dimension_count` rounded down to a multiple of 4 (58 -> 56) | `hybrid_models::qwen35_odd_half_rotary_forward_equals_safetensors` |

## Two-stage argmax (hand-applied mutants)

Rows longer than 2048 run `argmax_blocks` (one candidate per block) then `argmax_merge`
(reduce.metal, `eval/argmax.rs`). Each mutant below was applied to the MSL by hand and
`cargo test --release -p rustmlx --test argmax` run (measured 2026-12, M3 Ultra):

| mutant | killed by |
|---|---|
| merge's tree picks the later index on a tie | 6 of 7 tests (ties across blocks, signed zeros, all-equal, ...) |
| merge's per-thread combine picks the later index on a tie | `all_equal_rows` (only an all `-inf` row reaches that tie) |
| block stage picks the later index on a tie | `all_equal_rows`, `random_rows_every_length` |
| merge ignores NaN candidates | `nan_anywhere_selects_the_first_nan` |
| block stage ignores NaN | `nan_anywhere_selects_the_first_nan` |
| candidate written without its index (block start / 0) | 6 of 7 tests |
| every block reads row 0 | 4 tests (rows are independent) |
| the last element of each block skipped | 4 tests |
| block stage without the bit flush | **survives: equivalent on this GPU**, which flushes subnormal compare operands itself (as for the comparison ops, FP_CONTRACT.md); the flush keeps the result chip-independent |

## Flash attention above D 256 (hand-applied mutants)

Head dims 257 to 512 run the DC 4 decode kernels and the 8-row, 128-key-chunk prefill tile
(`flash_attention.metal`, `flash_attention_prefill.metal`, `flash.rs`; FP_CONTRACT_FLASH_KV.md "Head
dims above 256"). A script applied each mutant below, ran `cargo test --release -p rustmlx --test
flash_attention wide` and `--test flash_kv wide`, and restored the file (2026-12, M3 Ultra). Each
compiled and each made both runs fail:

| mutant | killed by |
|---|---|
| decode q tile 256 floats wide at DC 4 (rows overlap) | `wide_head_dims_decode`, `wide_fast_flash_fallback_is_flash`, `wide_head_dims_decode_rows_equal_prefill_rows`, `wide_head_dims_mutants_are_detected`; `wide::*` (3 tests) |
| decode chains for dims t + 128 (c & 1) (DC 4 recomputes dims 0..255) | the same |
| decode's single-segment store skips dims ≥ 256 | `wide_head_dims_decode`, `wide_fast_flash_fallback_is_flash`, `wide_head_dims_decode_rows_equal_prefill_rows`; `wide::wide_flash_window_*`, `wide::wide_flash_q8_*` |
| prefill q tile loads dims ≥ 256 as 0 | `wide_head_dims_prefill`, `wide_fast_flash_fallback_is_flash`, `wide_head_dims_mutants_are_detected`, ...; `wide::*` (3 tests) |
| host: DC 2 kernels selected for D 257..512 (`dims_per_thread`) | `wide_head_dims_prefill`, `wide_head_dims_decode`, `wide_fast_flash_fallback_is_flash`, ...; `wide::*` (3 tests) |

## DeepSeek-R1-Distill-Qwen dense LoRA & QLoRA

Automated order, rounding, and architecture mutants run on every `make check` in
`crates/rustmlx/tests/lora/deepseek_qwen.rs` (`deepseek_qwen_order_rounding_and_config_mutations_fail`,
`deepseek_qwen_zero_b_preserves_negative_zero`):
reversing adapter K-axis FMA order, replacing the fixed 256-lane loss reduction tree with a
sequential left fold, rounding intermediate `h = x32 @ A^T` or delta `d` to bf16, unsharing `x32`
across `q/k/v` (changing backward bf16 cotangent rounding), naive `base + s * (h @ B^T)` breaking
`-0` preservation, swapping `rope_theta` (`10000` vs `1000000`), dropping `q/k/v` biases, tying
`lm_head`, and `eval_with_fold_mutant` (M1–M6 decode at K = 3072, M2–M6 prefill) on a 4-bit MLX
affine `q_proj` with bias and f32 adapter.

Hand-applied source mutants (applied one at a time in the worktree, verified to fail, then
reverted; measured 2026-12, M3 Ultra):

| Mutant | Caught by |
|---|---|
| `reference::linalg::dot_chain`: reverse FMA loop `(0..k).rev()` | `deepseek_qwen::deepseek_qwen_dense_bf16_inference_and_lora_training_bit_exact` (GPU != CPU) |
| `LoraLayer::apply`: round intermediate `h` to `bf16` before `@ neg(B)^T` | `deepseek_qwen::deepseek_qwen_order_rounding_and_config_mutations_fail` |
| `nn_config_checks::check`: skip active `use_sliding_window` refusal | `deepseek_qwen::deepseek_and_qwen25_configs_parse_and_validate` |

## LoRA dropout (`FP_CONTRACT_LORA_DROPOUT.md`)

Automated mutants in `crates/rustmlx/tests/lora/dropout_targets.rs` (`dropout_matches_hand_graph_mutants_and_finite_differences`):
omitting `1 / (1 - p)` scaling (`NoScale`), shifting the step key (`WrongStep`), inverting the
keep mask (`InvertedMask`), and dropping the seed domain-separation XOR (`WrongSeed`). Every
mutant changes loss/gradient bits on GPU and CPU.

## `modules_to_save` (`FP_CONTRACT_MODULES_TO_SAVE.md`)

Automated mutants and fail-closed guards in `crates/rustmlx/tests/lora/modules_to_save.rs`:
truncating f32 master weights back to bf16 after each step (stalling small `lr` updates vs f32
masters), attaching a trained/cloned `modules_to_save` adapter without `install_into` (caught by
`check_model`), mutating an installed model weight mid-accumulation (caught by `apply()`), and
missing/wrong-shape/non-float saved tensors in `adapter_model.safetensors` (`Error::Format`).
Differentiation w.r.t. storage-dtype weights + exact widening `f32(g_w)` is checked bit-for-bit
against an independent graph with explicit `Cast(F32 -> BF16)` master leaves on GPU and CPU.

## Full dense fine-tuning (`FP_CONTRACT_FULL_FINETUNE.md`)

Automated mutants and parity gates in `crates/rustmlx/tests/finetune.rs`:
truncating f32 master weights back to bf16 after each step while keeping AdamW moments intact
(diverges from persistent f32 masters), external weight replacement mid-training (caught by
ABA-free installed handles), explicit `Cast(F32 -> BF16)` hand-graph gradient parity on both tied
(dual `TakeRows` + `Matmul` cotangents) and untied (with `q/k/v` biases) models on GPU and CPU, T3
central finite differences, and single-file + sharded safetensors checkpoint round-trips.

## MoE expert LoRA (`FP_CONTRACT_MOE_LORA.md`)

Automated mutants and parity gates in `crates/rustmlx/tests/moe_lora/` and `crates/rustmlx/src/moe/vjp.rs`:
`GatherMatmul` `dW` row-order permutation (`(1e8 + 1.0) - 1e8` vs `(1e8 - 1e8) + 1.0`), chunked vs
unchunked `dW` bit-identity (`chunk = 1, 2, 3, 5, 13` vs `M` across `F32`/`BF16`/`F16`),
active-primal pruning asserting zero `ScatterAddRows` nodes in `graph_stats` when experts are frozen,
naive `base + ((x @ A) @ B) * s` breaking `-0` preservation in `LoraLayer::apply_gathered`,
host-oracle `dW` verification (including unused experts and out-of-range indices across
`F32`/`BF16`/`F16`) plus T3 finite differences, dense-vs-expert tensor name mismatch (`Error::Format`),
and GPU == CPU == rerun training parity on dense, MLX 4-bit, and GGUF Q8_0 MoE models.
