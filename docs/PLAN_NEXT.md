# Plan: operators, fusion, autodiff, KV quantisation, paged attention

> **Archived design record.** This page keeps the original plan and decisions, with "done" notes
> added over time; several draft statements below are superseded (some are marked). For the current
> state see [ROADMAP.md](ROADMAP.md) and the [README](../README.md).

Status: A1, A2 and A3 sampling done. A3: Philox-4x32-10 keys/bits/uniform, Gumbel-max `categorical`, `argsort`/`argsort_ranks`/`sort`, `gather_last`, sequential `cumsum`, `random::sample` (temperature, top-k, top-p) and `LlamaModel::generate_sampled`; exit test A passes (seeded sampling identical on GPU and CPU and across runs, tests/model.rs). Still open in A3: `normal`, `pad`, general `gather`/`scatter`, RoPE scaling. A1: sign, selection, comparison, where, axis-set reductions, sum_to_shape, take_along_last, scatter_add_rows. A2: owned log, sqrt/rsqrt, logsumexp, log_softmax, cross_entropy. Decision 2 (log) was resolved by the exp precedent: an exactly specified algorithm, ≤ 1 ULP. Reordered by measurement: C (autodiff) before B (fusion). On an idle GPU a small dependent dispatch costs 5.6 us (4.4 us GPU); decode's fusible patterns (residual add + RMSNorm, q/k-norm + RoPE) would save about 4 dispatches per layer, roughly 0.8 ms of a 20 ms token (~4%). Fusion pays where graphs are long chains of small ops, i.e. training (backward and optimizer), so B's codegen is designed and measured against C's graphs. C done: vjp/grad/value_and_grad with rules for every primitive; SGD and AdamW (`rustmlx::optim`). Exit test C passes: a small decoder trained 50 AdamW steps (loss 7.97 -> 0.0064) has bit-identical parameters on GPU and CPU and across runs (tests/train.rs). Next: fine-tuning `LlamaModel` (parameter access, LoRA over frozen quantised weights), then B (fusion) against these graphs.

Originally a draft for discussion. It sits between the current state (decode at 50 tok/s short /
28 tok/s at 8k on a 4-bit Qwen3-4B, bit-identical GPU and CPU) and ROADMAP Phase 5–6 (now in [roadmap-history.md](roadmap-history.md#phases-26)).

Priority: the four "very important" capabilities ([roadmap-history.md](roadmap-history.md#from-exact-runtime-to-practical-alternative); all done) came first: quant
compatibility (GGUF), LoRA/QLoRA training, long context, and decode speed vs llama.cpp. Items below
serve them: E and D feed long context; C feeds LoRA.

## Documentation restructure (done)

The README becomes a landing page; usage moves to focused guides, one source of truth per topic.
- `README.md`: one paragraph on what rustmlx is (a bit-exact Metal runtime), a 30-second install
  plus a hello-inference snippet, supported models and formats (Qwen/Llama dense, Qwen MoE, GGUF
  Q8_0/Q4_K/Q6_K/Q4_K_M, MLX 4/8-bit), links to the guides, and a pointer to FP_CONTRACT.md. No
  full flag lists, hyperparameter tables, troubleshooting or contract details. (Later the README
  gained a task-to-command table; the full flag lists live in [CLI_REFERENCE.md](CLI_REFERENCE.md).)
- `docs/inference.md`: loading safetensors and GGUF, greedy and sampled generation, flags, memory
  (the pool cap, `device_info`), troubleshooting (unsupported quant types, the first-use compile).
- `docs/lora.md`: training a LoRA/QLoRA adapter, choosing r and alpha, rsLoRA, PEFT export,
  loading an existing adapter.
- `docs/unsloth.md`: using an Unsloth-trained adapter in rustmlx and the reverse, through PEFT
  files. It makes no claim that Unsloth calls rustmlx, and links to `docs/LORA_INTEROP.md` for the
  facts rather than repeating them.
- `docs/moe.md`: MoE loading, memory, attention + packed-expert LoRA.
- `docs/contract.md`: a short version of the T2 rules, linking to the full FP_CONTRACT.md.
- Examples referenced from each guide: `generate.rs` (exists), a LoRA training example, and a
  PEFT-adapter loading example.
- Done: `README.md` (landing page), `docs/inference.md`, `docs/lora.md` (was LORA.md),
  `docs/unsloth.md`, `docs/moe.md`, `docs/contract.md`, and `docs/developing.md` (crate layout,
  engineering rules and checks, moved out of the README). Loading a PEFT adapter is
  `generate --adapter`, so it has no separate example.

## Decided contract changes for quantised matmul (all done; 3 and 4 as opt-in modes)

Taken to reach the llama.cpp speed target, all still GPU == CPU exact (T2); only the definition of
the bits moves, with the reference updated in lock-step and FP_CONTRACT written before code:
1. **Dequantised weights stay f32 inside the FMA chain** (no rounding to the activation dtype first),
   for every quantised matmul path: MLX affine, GGUF and MoE gathered, decode and prefill alike. The
   reference graph becomes `R(chain(f32(x), dequant_f32(W)))`. Measured: decode matvec -15%.
2. **Split-K by pinned K segments** for the same quantised matmul family: each output is the
   fixed-order sum of per-segment FMA chains (segment size fixed, e.g. 256 = one K-quant
   super-block; each chain from +0; segments folded in a pinned order). It is defined identically for
   decode and prefill, so cached decode == prefill and batched == single keep holding, and a row's
   result never depends on how many rows are in the call. Decode parallelises over segments; prefill
   accumulates per segment and folds. Dense matmul is unchanged.
3. **Opt-in flash attention** (`--attn flash`): a pinned online-softmax definition (fixed key-block
   size and order, owned exp), itself GPU == CPU exact. A different numerical model from the default
   attention, which stays the default and unchanged. Done (FP_CONTRACT "Flash attention").

Order: 1, 2 and 3 are done; decision 4, the opt-in f32-residual mode, followed (done, see "Next").

4. **Opt-in "f32 residual stream, half-precision matmul operands" mode for F16/BF16 GGUF files**
   (decided; next: split-K and flash attention have landed). The residual stream, norms and attention stay f32; only the values
   entering a matmul are rounded to the weights' storage dtype, and the FMA chain accumulates in
   f32, with the result stored as f32. This matches llama.cpp's Metal precision and removes the
   F16-file reversal measured in docs/EVAL.md. It is a loader flag/model option, documented in
   FP_CONTRACT as a bit-changing choice. The DEFAULT stays the current f16 residual stream (existing
   hashes and tests unchanged). It comes after split-K so both bit-changing decisions land in a
   known order and the suite locks the combination.

**1 + 2 done** (FP_CONTRACT "Quantised matmul family", v2): f32 dequantised weights, segments of
S = 256 (`reference::linalg::QSEG`), each chain from +0, a sequential left fold in segment order,
one rounding to the activation dtype; identical for decode (matrix-vector, one lane per (column,
segment)) and prefill (tiled, a running total folded at every segment boundary) and for the MoE
gathered kernels. Measured in PERFORMANCE.md "Performance analysis" (split-K round). The x-gradient
through quantised layers is unchanged (`g @ dequantize(W)`, the stored weights rounded to x's
dtype): an option for later is the f32 weights there too.

## Known small issues (from the quantiser work)

- Fixed: the `add_prefix_space` "tokenizer" difference on a leading newline. Our tokenizer.json
  encoding equals HF `tokenizers`; the converter fingerprints through transformers'
  `AutoTokenizer`, which overrides a top-level ByteLevel's `add_prefix_space` from
  `tokenizer_config.json` (default false). The fingerprint now applies that override
  (docs/QUANTIZE_SAFETENSORS.md, "Pre-tokenizer fingerprint").
- Fixed: safetensors -> GGUF writes `general.name`/`basename`/`finetune`/`version`/`size_label`
  and the model-card keys as `convert_hf_to_gguf.py` derives them (`hf_to_gguf::metadata`; a model
  card whose relevant keys use YAML outside our subset is refused). Still open: Llama checkpoints
  must declare `PreTrainedTokenizerFast`.
- Quantiser (superseded, all now done): per-expert imatrix entries (one `counts` per expert
  matrix, `rustmlx::imatrix`), the Q5_K -> Q5_1 fallback (`gguf_quantize/plan.rs`), the native
  `rustmlx imatrix` collector, and row-parallel `--threads` ([roadmap-history-capabilities.md](roadmap-history-capabilities.md#gguf-item-1-file-config-tokenizer-quantised-types-quantiser)).

## Precision & Dual-Mode Execution Policy

Training (`lora-train`, `dpo-train`, `full-train`, `imatrix`), autodiff, library APIs, and the T2
test suite stay strictly on **`ExecMode::Exact` (T2)**: f32 arithmetic, `fp contract(off)`,
`math_mode(safe)`, `0-ULP` GPU == CPU. Production inference CLIs (`serve`, `generate`, `bench-*`,
`eval-ppl`, `long-context`) default to **`ExecMode::Fast` (T1)** — hardware `simdgroup_matrix` 8×8
dense/GGUF/MoE/Flash-Attention prefill kernels isolated under `crates/kernels/src/msl/fast/` and
guarded by `crates/policy/tests/t1_isolation.rs` — while `--exact` / `--t2` route identically to T2.

## Ground rules (all five areas)
- **T2 by construction.** Every new op has a `reference` twin. Every fused or derived kernel is
  defined as an existing graph, op for op, with each intermediate rounded to its dtype as the
  graph would store it. No split-K, no atomics, no unordered accumulation, no Metal math library.
- **Evidence per op:**
  - GPU == CPU == independent oracle, on random and adversarial inputs: NaN/inf, the 2^-126
    flush boundary, signed zeros;
  - exhaustive 2^32 or 2^16 sweeps where a single-input op allows it;
  - a mutation check showing each test catches a non-equivalent change.
- **New semantics are written into `docs/FP_CONTRACT.md` before code.** For example: comparisons
  flush operands by bit manipulation first, and `relu(x) = x > 0 ? x : +0`.
- **Model variants that change numerics** (KV quantisation) are opt-in and documented as different
  models. They are exact GPU == CPU for that definition and come with a quality measurement.

## Dependency graph
```
            ┌──────────────────────────────┐
            │ A. operators (foundation)    │
            └──┬─────────────┬─────────────┘
               │             │
   ┌───────────▼──┐   ┌──────▼───────────┐     ┌────────────────────┐
   │ B. fusion    │   │ C. autodiff      │     │ D. KV quantisation │
   │ (compile)    │──▶│ (VJP, training)  │     │ (needs A: rint on  │
   └──────────────┘   └──────────────────┘     │  GPU, min/max)     │
                                               └─────────┬──────────┘
                                                         │
                                               ┌─────────▼──────────┐
                                               │ E. paged attention │
                                               │ (+ batching API)   │
                                               └────────────────────┘
```
B helps C (training graphs are long chains of small elementwise ops) but does not block it.

## A. Operators

Each op ships with contract text, reference, kernel, tests and a mutation check.

| Tier | Ops | Why | Exactness notes |
|---|---|---|---|
| A1 | `neg`, `abs`, `maximum`/`minimum`, comparisons (`eq lt le gt ge ne`), `where`, `relu`, `clamp` | autodiff (masks, relu backward), sampling, numerics | compare after bit-flush (FP_CONTRACT rules); `neg`/`abs` are sign-bit operations, specified for NaN and -0; `max(NaN, x)` = NaN |
| A1 | reductions over an axis set (+ `keepdims`), `sum_to_shape` | broadcast backward, losses | fixed tree per output, defined over the flattened reduced axes in row-major order |
| A1 | `scatter_add` (rows) | `take_rows` backward (embedding gradient) | duplicate indices accumulate in index order, serially per output row; no atomics |
| A2 | owned `log` (f32), `log_softmax`, `logsumexp`, `cross_entropy` | training loss, perplexity | `log` is owned like `exp`: correctly rounded or exactly specified, exhaustively tested over 2^32; composites are defined graphs |
| A2 | `sqrt`, `rsqrt` elementwise | norms, Adam | hardware is correctly rounded (exhaustive, measured); expose as ops |
| A2 | `sigmoid`, `tanh`, `gelu` (tanh and erf forms) | Gemma/GPT models, activations | defined compositions of owned `exp`/`log` ops, or owned kernels with their own exhaustive tests; `erf` needs an owned implementation |
| A3 | counter-based RNG (Philox-4x32 on GPU), `uniform`, `normal`, `categorical`, `top_k`, `top_p` | sampling identical on GPU and CPU; dropout | integer-only RNG is exact; `top_k` / `argsort` are selections with a defined tie order (lower index first) |
| A3 | `cumsum` (defined sequential or fixed-tree order), `sort`/`argsort`, `pad`, `gather`/`scatter` (general) | top-p sampling, misc. | order fixed by contract |
| A3 | RoPE scaling (llama3, yarn, linear) | Llama 3.x, long-context Qwen | owned f64 host tables (as today) |

Exit test A: a sampling loop (temperature, top-k, top-p, seeded) generates identical tokens on GPU
and CPU; an fpcheck-style exhaustive sweep for `log`.

## B. Fusion (`compile`)

The current hand-fused kernels (attention, `swiglu`, `qmatvec`) are proofs of the rule. B
generalises it.
- **API:** `compile(f)` traces `f(&[Array]) -> Result<Vec<Array>>` with placeholder inputs,
  caches the traced graph by (input shapes, dtypes, devices), and replays it with fused kernels.
  No hidden global state: the compiled function owns its cache.
- **Codegen:** one table declares, per primitive, its `reference::ops` sequence and its MSL
  spelling. The generator emits a fused kernel for maximal elementwise/broadcast/cast regions
  with a single output (later multi-output). Each intermediate goes through
  `T::store`/`T::load` for its dtype exactly as the graph would store it. The pipeline cache is
  bounded and keyed by the region's canonical form.
- **Measured baseline (tests/train.rs `profile_training_step`).** One forward + backward + AdamW step of
  the test decoder is 614 graph nodes: 269 free views, about 250 small elementwise ops (Mul 118, Add 60,
  Div 38, Sub 17, Sqrt 11, ...), 29 matmuls, 22 copies. That is 369 dispatches, averaging about 3.8 us of
  GPU time each, so overhead dominates (2.2 ms wall, 1.4 ms GPU). v1 therefore fuses elementwise regions
  at eval time into generated kernels with multiple outputs: e.g. one parameter's AdamW update writes
  p, m and v from one dispatch.
- **v1 done.** Eval-time elementwise-region fusion: generated multi-output kernels, structural cache
  keys, writes only the outputs needed outside a region. Training step (median of 20): 369 -> 188
  dispatches, GPU 1.62 -> 0.91 ms (-44%), wall 2.37 -> 1.74 ms (-27%). Decode unchanged (~50 tok/s), as
  measured beforehand.
- **v2 (epilogues) done.** Matmul and sum/mean/max reductions head regions through an epilogue visitor
  (the kernel body is unchanged); reshape aliases join their source's region; the slot budget counts only
  outputs actually needed. Training step: 188 -> 171 dispatches; GPU time within noise of v1 (0.84-0.98
  ms vs 0.91-0.93 ms; clock-state noise between runs is about ±0.5 ms).
- **Plan cache done.** Host phases per training step before: topo 0.05, liveness 0.05, plan 0.21, codegen
  and lookup 0.11, encode 0.15, commit and wait 1.23 ms (GPU about 0.85). A structural plan cache removes
  plan and codegen on repeated graphs: wall 1.86 -> 1.57 ms (-16%). The remaining gap to GPU time is
  idle GPU time while the host prepares the single command buffer, plus completion latency. Next lever:
  commit in chunks so the GPU starts while encoding continues.
- **Weight-gradient rewrite done** (approved contract change). Batch-shared 2-D weights matmul over
  flattened rows, so dW is one chain (FP_CONTRACT autodiff). Training step: 171 -> 155 dispatches; the
  transposed copies and batch reduces for weight gradients are gone.
- **Why the reach is limited (traced).** Most remaining single ops read a weight gradient through a
  transpose view of a batch `Reduce(Sum)`, or a row statistic through a broadcast. Neither is an epilogue
  (another element's value). The fix for the first is in autodiff: compute a broadcast weight's gradient
  as one matmul in the right orientation (`G^T A` over flattened batch) instead of per-batch matmul +
  transposed copy + reduce. This changes the reduction order of weight gradients (one FMA chain over all
  rows), which is a contract-level decision, not a fusion rule. The second needs a reduce-then-broadcast
  pattern with its own gate.
- **Next candidates**, measured on the training graph: epilogues after matmul and norms;
  `log_softmax` + `cross_entropy`; reductions that are immediately broadcast into elementwise ops;
  host-side planning cost (about 0.8 ms per step).
- **Order of targets** (by measured value):
  1. decode's ~13 small dispatches per layer: q/k-norm + RoPE, residual add + RMSNorm, and
     the logits epilogue (worth roughly 5 ms of a 20 ms token);
  2. training elementwise chains (optimizer updates, activations and their backward);
  3. reduction prologue and epilogue (norms);
  4. matmul epilogues (bias, residual).
- **Evidence:** a property test generates random graphs of fusible ops (shapes, broadcasts,
  dtypes, adversarial values) and asserts compiled == uncompiled bits on both streams, plus
  dispatch-count reduction and wall time.

## C. Autodiff (reverse mode)
- **API:** `vjp(f, primals, cotangents)`, `grad(f)`, `value_and_grad(f)` as function transforms
  over the lazy graph, MLX-style. Gradients are graphs too, so they are exact GPU == CPU by
  construction, and higher-order gradients follow.
- **Accumulation order is part of the contract.** When a value feeds several consumers, its
  cotangent is the sum of their contributions in a fixed order: consumers in reverse topological
  order of the forward trace, left to right. Training is then deterministic run to run and
  identical on GPU and CPU.
- **Rules per primitive:**

  | Primitive | VJP |
  |---|---|
  | `Binary` | standard |
  | `Exp` | `g*y` |
  | `View` (transpose, reshape) | inverse view |
  | `View` (broadcast) | `sum_to_shape` (A1) |
  | `View` (slice) | `write_slice` into zeros |
  | `Cast` | cast back |
  | `Reduce` sum/mean | broadcast |
  | `Reduce` max | `where`(argmax) |
  | `Softmax` | `y*(g - sum(g*y))` |
  | `RmsNorm`, `LayerNorm` | defined graphs |
  | `Matmul` | `g @ Bᵀ`, `Aᵀ @ g` |
  | `Concat` | slices |
  | `TakeRows` | `scatter_add` (A1) |
  | `Rope` | rope with `-sin` (exact: same products) |
  | `Attention` | the unfused graph's VJP first; fused backward kernels later, defined as that graph |
  | `SwiGlu` | defined graph |
  | `Dequantize`/`QMatmul` | gradient w.r.t. x only (frozen quantised weights: LoRA/QLoRA) |
  | `WriteSlice` | split the cotangent |
- **Optimizers:** SGD, AdamW as defined graphs (fused by B later).
- **Evidence:**
  - every rule checked against central finite differences in f64 on the host (a tolerance test
    marked T3, the only tolerance-based tests in the suite);
  - analytic hand gradients on small cases;
  - GPU == CPU bits for every gradient.
- **Exit test C:** train the synthetic Qwen3-style model for 50 AdamW steps. The loss decreases,
  and every parameter's bits after training are identical on GPU and CPU and across runs.
  Deterministic training is a distinguishing property worth demonstrating.

## D. KV-cache quantisation (opt-in model variant)
Status: done as designed (group 64 pinned, 32 allowed; one packed u32 row per (token, KV head) holding
values and parameters). Measured against the design's expectation: decode attention turned out
latency-bound (sequential P·V chains), not bandwidth-bound, so 8-bit saves 47% of KV memory but
does not speed attention up (15-25% slower decode). Quality gate numbers, the sliding window with
sinks and chunked prefill: [roadmap-history-capabilities.md](roadmap-history-capabilities.md#long-context-item-3).
- **Definition:** on write, each (token, KV head) row of `head_dim` is quantised in groups (32 or
  64; 8-bit, later 4-bit) with MLX's affine scheme, computed on the GPU with the same ops as
  `reference::quant::quantize`: exact min/max selection, then `div`, `rint`, clamp. Attention is
  defined as attention over the dequantised cache, `R(fma(s, q, b))`, so it stays exact
  GPU == CPU. It is a different model numerically from the bf16 cache.
- **Kernels:** `attn_scores`/`attn_pv` read packed K/V plus scales and dequantise in registers.
  Expected effect: attention is bandwidth-bound (328 GB/s of 344 at 8k), so 8-bit should roughly
  halve its time and 4-bit more.
- **API:** `KvCache::quantized(bits, group)`; the default stays bf16.
- **Quality gate:**
  - logit KL divergence against the bf16 cache over a prompt set;
  - greedy-agreement rate;
  - perplexity on a held-out text.

  Reported, not hidden. 8-bit is expected to be near-neutral; 4-bit (or keys at 8 / values at 4)
  needs evidence.

## E. Paged attention (and the batching it serves)
- **Needed when** serving several sequences (batched decode) or reusing long shared prefixes.
  Single-sequence chat does not need it.
- **Design:**
  - a KV pool of fixed blocks (`[blocks, Hkv, B=256, D]`), a per-sequence block table (u32), and
    refcounted blocks shared by prefixes;
  - copy-on-write when a shared partial block is appended to;
  - attention kernels take the block table and read keys in the same j order, so values and order
    are unchanged and the result stays exact.
- **Open design point:** the pool is shared mutable state across sequences, beyond what
  `write_slice` donation covers (one unshared buffer). It likely needs an explicit `KvPool`
  resource outside the array graph, whose writes are ordered by `eval`. Design and review this
  before any code.
- **Exit test E:** N sequences of different lengths, batched, produce logits bit-identical to
  running each alone. A shared-prefix fork gives identical results to two independent runs.

## Proposed order and rough size
1. **A1 + A2 log** (about 1 week): unblocks C and D.
2. **B v1** for the decode patterns (about 1 week), with a measured win.
3. **C** (2–3 weeks): rules, finite-difference checks, the deterministic training demo.
4. **D** (about 1 week + quality study).
5. **A3** sampling/RNG (about 1 week), in parallel with C.
6. **E** with a batching API (2+ weeks), after a design review.

Still outstanding from earlier: NFC in the tokenizer (small), prefill speed (an 8k prompt takes
about 145 s then; 10.9 s after the prefill milestone), fpcheck baselines on other chips.

## Decisions needed
1. **Order.** Training (C) first, or inference features (D, A3 sampling, E) first?
2. **`log`.** Correctly rounded (a harder proof, but the most portable statement) or an exactly
   specified implementation (simpler; bits defined by our algorithm, as `exp` is)?
3. **Training scope.** Full fine-tuning in bf16/f32, or LoRA on frozen quantised weights first
   (needs only the x-gradient through `QMatmul`)?
4. **Batching API.** Decided (2026-12-11): multi-sequence serving is **not** a goal for now. E
   (paged attention, continuous batching, defragmentation) is deferred until serving is explicitly
   in scope; the single-sequence KV cache is sufficient (docs/COMPACTION.md). *Superseded:*
   `rustmlx serve` now does multi-slot `B > 1` batched decode over per-slot caches with a CoW radix
   prefix cache; the block-table pool (`kvcache::PagedKvPool`) exists but serve does not use it yet.

## Next (decided 2026-12-11)
1. GGUF MoE (loader mapping + gathered GGUF kernels), with Qwen3.5 GGUF loading.
2. LoRA on hybrid models (remove the refusal).
3. The bf16 gap vs HF on Qwen3.5 (**done**, `docs/LINEAR_ATTENTION.md`): traced on `Qwen3.5-0.8B`
   against HF `f32`, HF `bf16` WY-chunked prefill, and HF `bf16` recurrent decode (`KL_mean = 5.57e-4`
   for `rustmlx bf16 vs HF f32` vs `5.42e-4` for `HF bf16 chunked` and `5.14e-4` for `HF bf16 recurrent`;
   the ~4x higher token-0 KL `~2.0e-3` occurs in HF's own `bf16` run as well, and `KL_rest` for `t >= 1`
   is `4.97e-4` vs `4.88e-4`). Both sit at equal `bf16` rounding radius from `f32`; no code change needed.
4. More quant formats (IQ1/2/3, TQ, MXFP4) only when a wanted model needs one. (Later done: all of
   them load; `NVFP4`, `Q1_0`, `Q2_0` and `PTQ1_0` were added after.)
5. Performance tidy-ups (Q6_K matvec, MoE routing fusion) only after profiling shows them.
   Follow-up (16-bit KV store, **done**): `f16` flash decode slowdown traced to 16-element K/V load
   batches + per-element predicated `half -> float` Phase 3 loads crossing a register-occupancy
   cliff in `rx_fl_body` (`RxF16::load` was already hardware `float(half)`). Hoisting the
   unpredicated full-block Phase 3 path and using 8-element K/V batches cut 32k `f16` flash decode
   2.1x (`502.9 -> 241.8 us`, now faster than `bf16` `253.3 us` and `f32` `404.6 us`; identical bits).
Then decision 4 above (**done**, `docs/FP_CONTRACT_GGUF_F32_RESIDUAL.md`: opt-in `--f32-residual` / `GgufLoadOptions { f32_residual: true }` keeps 2-D/3-D `F16`/`BF16` weights zero-copy while running an `F32` residual stream via mixed-output `(T_w, T_w) -> F32` matmul/matvec/gather_matmul).

## Dense Qwen2.5 & DeepSeek-R1-Distill-Qwen LoRA / QLoRA (done)

Verified `DeepSeek-R1-Distill-Qwen-7B` (real checkpoint + synthetic), `DeepSeek-R1-Distill-Qwen-14B`
(verbatim config + tokenizer), and Qwen2.5-family dense checkpoints (`Qwen2ForCausalLM`,
`model_type: "qwen2"`, q/k/v biases, no q/k norms, untied `lm_head`) on the existing `rustmlx::lora`
path (frozen bf16 base + f32 adapters) and existing MLX 4-bit affine / GGUF QLoRA paths.

**Differences from base Qwen2.5-7B:**
- **Config:** `DeepSeek-R1-Distill-Qwen-7B` is distilled from `Qwen2.5-Math-7B`, so `rope_theta = 10000`
  (vs `1000000.0` in base `Qwen2.5-7B` and `DeepSeek-R1-Distill-Qwen-14B`), `max_position_embeddings = 131072`,
  `sliding_window = 4096` with `use_sliding_window = false`, `rms_norm_eps = 1e-6` (`1e-5` on 14B),
  and `config.json` lists `bos_token_id = eos_token_id = 151643` while `tokenizer_config.json` uses
  `151646` (`<｜begin▁of▁sentence｜>`) for BOS and `151643` (`<｜end▁of▁sentence｜>`) for EOS.
  Safetensors keys are identical to Qwen2.5 (zero renames). Added fail-closed `hidden_act` and
  sliding-window checks (`crates/rustmlx/src/nn_config_checks.rs`, covering Qwen2/3 `max_window_layers`
  default 28, Mistral's absent `use_sliding_window`, and `transformers >= 4.53` `layer_types`).
- **Tokenizer & chat format:** Official 7B and 14B `tokenizer.json` are identical: `NFC` normalizer,
  exact Qwen `Split` + `ByteLevel` pre-tokenizer, `ByteLevel` post-processor/decoder, and 22 remapped
  added tokens (`151643` `<｜end▁of▁sentence｜>`, `151644` `<｜User｜>`, `151645` `<｜Assistant｜>`,
  `151646` `<｜begin▁of▁sentence｜>`, `151648` `<think>`, `151649` `</think>`). Because `tokenizer.json`
  uses a `ByteLevel` post-processor (no `TemplateProcessing`), `Tokenizer::from_file` does not
  auto-prepend BOS on `--raw --add-special` (whereas GGUF honours `tokenizer.ggml.add_bos_token = true`);
  both `generate` and `lora_train` wrap DeepSeek chat turns identically with
  `<｜begin▁of▁sentence｜><｜User｜>{prompt}<｜Assistant｜><think>\n` and stop/terminate on
  `<｜end▁of▁sentence｜>`.
- **Measured on real `DeepSeek-R1-Distill-Qwen-7B` (M3 Ultra):**
  - Load + greedy generate (`examples/generate`, 28 layers bf16): 8.8 s load, 15.5 tok/s prefill,
    5.6 tok/s decode, coherent R1 chain-of-thought.
  - Full 28-layer GPU LoRA (5 AdamW steps, q/k/v/o, r = 8): loss `14.3876 -> 4.5647`, `B = 0`
    identity, rerun bit-identical, frozen base unchanged, PEFT save/load bit-identical.
  - Real 7B 2-layer slice (`3584 / 18944 / 28 / 4 / 128`, 2 AdamW steps, q/k/v/o + MLP): GPU == CPU
    bit-exact on logits, losses, gradient norms, and updated adapters for both dense bf16
    (`14.712321 -> 14.317348`) and existing MLX 4-bit affine QLoRA (`14.820312 -> 14.423204`).
  - Synthetic DeepSeek-Qwen2 dense bf16, MLX 4-bit, and GGUF Q8_0/Q4_K/Q6_K QLoRA plus order,
    rounding, `-0`, config, and 4-bit fold (M1–M6) mutation tests run in `make check`
    (`crates/rustmlx/tests/lora/deepseek_qwen.rs`, `docs/MUTATION.md`).
- **User-facing LoRA targets, defaults & dropout (Stages 1–2 done):**
  - `LoraConfig::all_linear()`, `LoraConfig::for_model(&Config)` (defaults to `all-linear` on dense
    and non-MoE hybrid models, and PEFT-interoperable attention-only on MoE models), and
    `LoraConfig::parse_targets` (`all-linear`, `attn`, `mlp`, `attn+mlp`, `experts`, `attn+experts`,
    `linear-attn`, or comma-separated names); `lora_train` exposes `--targets`, `--dropout`,
    `--rank-pattern`, `--alpha-pattern`, and `--layers`.
  - Bit-exact Philox-4x32-10 training-time `lora_dropout` (`docs/FP_CONTRACT_LORA_DROPOUT.md`),
    with PEFT `adapter_config.json` round-trip, inference-off guarantee, and GPU == CPU == rerun
    + finite-difference + mutation tests (`crates/rustmlx/tests/lora/dropout_targets.rs`).
- **`modules_to_save` alongside LoRA (Stage 4a done):**
  - Full-rank training of decoder RMSNorms (`input_layernorm`, `post_attention_layernorm`, `q_norm`,
    `k_norm`, final `norm`) and untied dense `lm_head` with f32 master weights
    (`docs/FP_CONTRACT_MODULES_TO_SAVE.md`), PEFT 0.22.0 save / fail-closed `LoraAdapter::load_into`,
    and CLI flags (`--train-norms`, `--train-lm-head`, `--modules-to-save`) in `lora_train` and
    `generate --adapter`. Verified GPU == CPU == rerun, explicit `Cast(F32 -> BF16)` hand-graph
    gradient parity, T3 finite differences, and mutation tests
    (`crates/rustmlx/tests/lora/modules_to_save.rs`).
- **Full dense fine-tuning & checkpoint export (Stage 4b done):**
  - `rustmlx::finetune` (`FullTrainer`, `FullTrainConfig`, `save_safetensors`,
    `save_safetensors_sharded`, `save_checkpoint`) and `examples/full_train` for dense `F32`/`BF16`/
    `F16` checkpoints (tied or untied, with or without biases and `q/k` norms, optional
    `--freeze-embed`), with f32 master weights (`docs/FP_CONTRACT_FULL_FINETUNE.md`).
  - Splits fused `qkv`/`gate_up` back into Hugging Face safetensors layout (single file or 4 GiB
    shards + `model.safetensors.index.json`). Verified GPU == CPU == rerun, explicit
    `Cast(F32 -> BF16)` hand-graph gradient parity (tied & untied), T3 finite differences,
    single/sharded reload parity, and f32-master truncation mutation (`crates/rustmlx/tests/finetune.rs`).
- **MoE expert LoRA (Stage 3 done):**
  - Deterministic chunked `Prim::GatherMatmul` weight gradient `dW` (`crates/rustmlx/src/moe/vjp.rs`,
    active-primal gated in `grad.rs` so frozen experts build zero `ScatterAddRows` nodes) and opt-in
    rustmlx-only packed 3-D expert LoRA adapters (`[E, r, in]` / `[E, out, r]` on
    `mlp.switch_mlp.{gate,up,down}_proj`, `docs/FP_CONTRACT_MOE_LORA.md`). `LoraConfig::for_model`
    keeps attention-only as the PEFT-interoperable MoE default; `--targets` adds `experts` and
    `attn+experts`. Verified GPU == CPU == rerun on dense, MLX 4-bit, and GGUF Q8_0 MoE models with
    dropout, batching, accumulation, `modules_to_save` norms, save/load round-trips, host-oracle
    and chunked `dW`, T3 finite differences, and order / `-0` mutations (`crates/rustmlx/tests/moe_lora/`).
- **Model support matrix additions:**
  - `DeepSeek-R1-Distill-Qwen (7B/14B)` — LoRA, QLoRA, full fine-tune, export.
  - `Qwen35-MoE GGUF` (`qwen35moe`, single-file and multi-shard `*-00001-of-0000N.gguf`, `qwen35`/`qwen4` GGUF pre-tokenizer) — supported (inference, LoRA/QLoRA, `SparseMoe` + packed expert LoRA).
  - `Qwen4-35B-A3B` (`qwen4exp` GGUF, single-file and multi-shard `*-00001-of-0000N.gguf`) — supported: 4-stream low-rank hyper-connections (`hc_*`, `output_hc_*`), QSA lightning-indexer sparse attention (`indexer.*`), demand-paged sliced 160M-row N-gram `per_layer_token_embd` (`ple_*`), `sigmoid`-gated Gated DeltaNet, `SparseMoe`, and LoRA / packed-expert QLoRA (`docs/FP_CONTRACT_QWEN4.md`, `crates/rustmlx/tests/qwen4.rs`).
  - `Llama-4-Scout-17B-16E` (`llama4` GGUF, single-file and multi-shard `*-00001-of-0000N.gguf`, `"llama4"` GPT-4o pre-tokenizer) — supported: iRoPE (`3` interleaved-RoPE + post-RoPE Q/K RMSNorm + 8192-chunk local attention + `1` NoPE with temperature scaling), `rope_freqs.weight`, sigmoid pre-input MoE routing (`weight_before_ffn`), ungated shared expert, and LoRA / packed-expert QLoRA (`docs/FP_CONTRACT_LLAMA4.md`, `crates/rustmlx/tests/llama4.rs`).
- **Ordinary (`bf16`/`f16`/`f32` safetensors) LoRA, deterministic `merge_into` / `lora_merge`, & HF per-expert MoE interop (done):**
  - `LoraAdapter::merge_into`, `LoraAdapter::merge_attached`, `lora::save_merged_checkpoint`,
    `lora::save_merged_safetensors`, `LlamaModel::is_dense_float`, `lora::estimate_memory`,
    `examples/lora_merge`, and `lora_train --save-merged` / `--merged-dtype`
    (`docs/FP_CONTRACT_LORA_MERGE.md`), matching PEFT `merge_and_unload` within `LOGIT_TOL = 1e-5`
    and refusing quantised/GGUF bases fail-closed without mutating `model`.
  - Official Hugging Face dense per-expert 2-D MoE safetensors (`mlp.experts.{0..E}.{gate,up,down}_proj.weight`)
    loading & merged-checkpoint export, plus 2-D PEFT per-expert MoE adapter load and export
    (`LoraAdapter::save_peft`, `lora_train --peft-experts`; `crates/rustmlx/tests/lora_merge.rs`,
    `crates/rustmlx/tests/peft_interop.rs`).
