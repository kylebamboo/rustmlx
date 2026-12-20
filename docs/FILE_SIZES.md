# File sizes: measurements, caps and the split plan

Goal: every file is small enough for an LLM agent (or a person) to read whole, or to read
just the part it needs, without using up its context. This page measures the tree, sets the
caps that `crates/policy/tests/size_caps.rs` (`files_stay_within_size_caps`) enforces, and gives
a split plan for each oversized file, in order, with what can be done now and what must wait.

Measured on main at `01e227c` (2026-12). Token estimates use bytes / 3.5 for code (Rust, MSL,
Python: identifiers, punctuation and indentation tokenise densely) and bytes / 4 for prose
(Markdown). They are estimates for budgeting, not tokenizer counts.

## Why the size of a file matters here

- **Tokens, not lines, are the budget.** A file-reading tool returns up to about 2000 lines by
  default, so `eval.rs` (2278 lines) does not even fit one read. But the real limit is
  tokens: `eval.rs` is about 33k tokens. An agent making a change typically reads 5 to 15
  files plus diffs, test output and its own reasoning. With a ~200k-token context, about 7k
  tokens per file lets it hold ten whole files in a third of its context; one 33k-token file
  costs as much as five.
- **Partial reads lose context.** An agent that reads lines 1100–1300 of a 2000-line file does
  not see the helpers, constants and invariants defined elsewhere in the file, and edits
  against assumptions. A file that fits one read is read whole.
- **Edits need unique anchors.** Search-and-replace edits need an `old_string` that occurs once.
  `eval.rs` has two parallel matches (`encode_gpu` and `run_cpu`) with identical arm heads
  (`Prim::Binary(op) => {`), so edits there fail or need large anchors.
- **Parallel agents conflict less.** Three agents are editing `eval.rs` right now. Modules
  split by topic (the quant arms, the attention arms, the scheduler) put their edits in
  different files.
- **Lines over 2000 characters are truncated** by the file-reading tool, so no readable file
  may have one.

## Measurements

All files under `crates/` (`.rs`, `.metal`), `docs/`, `scripts/` and the examples. "Read as":
**W** = a module an agent edits and should read whole; **P** = read the part needed (tests by
test name, docs by section); **S** = search, never read whole (test fixtures, generated tables).

Totals: 93 source files, 357k tokens; 41 test files, 167k; 14 docs, 76k; 2 generated tables,
11k; 19 fixtures, 678k (`.json`, `.gguf` excluded from the policy). 97 of the 150 non-fixture
files are under 4k tokens and need nothing.

| # | file | lines | bytes | ~tokens | longest | >140 | read as |
|--:|---|--:|--:|--:|--:|--:|---|
| 1 | `crates/rustmlx/src/eval.rs` | 2278 | 116170 | 33.2k | 221 | 27 | W |
| 2 | `docs/FP_CONTRACT.md` | 1092 | 93924 | 23.5k | 392 | 9 | P |
| 3 | `crates/rustmlx/tests/lora.rs` | 1331 | 71885 | 20.5k | 268 | 26 | P |
| 4 | `crates/rustmlx/src/array.rs` | 1377 | 62498 | 17.9k | 154 | 6 | W |
| 5 | `docs/ROADMAP.md` | 853 | 64863 | 16.2k | 888 | 16 | P |
| 6 | `crates/rustmlx/src/lora.rs` | 1085 | 52082 | 14.9k | 212 | 23 | W |
| 7 | `crates/reference/src/gguf_quant.rs` | 1069 | 47483 | 13.6k | 166 | 3 | W |
| 8 | `crates/rustmlx/src/hf_to_gguf/metadata.rs` | 1088 | 46137 | 13.2k | 226 | 11 | W |
| 9 | `docs/QUANTIZE.md` | 743 | 50896 | 12.7k | 518 | 13 | P |
| 10 | `crates/rustmlx/src/hf_to_gguf.rs` | 891 | 44267 | 12.6k | 479 | 21 | W |
| 11 | `crates/rustmlx/tests/gguf_quant.rs` | 852 | 41258 | 11.8k | 180 | 3 | P |
| 12 | `crates/rustmlx/src/gguf.rs` | 987 | 39732 | 11.4k | 163 | 11 | W |
| 13 | `crates/rustmlx/src/nn.rs` | 805 | 38015 | 10.9k | 180 | 10 | W |
| 14 | `crates/rustmlx/tests/gguf.rs` | 784 | 37953 | 10.8k | 198 | 10 | P |
| 15 | `crates/metal/src/lib.rs` | 865 | 37564 | 10.7k | 140 | 0 | W |
| 16 | `crates/rustmlx/tests/gguf_quantize.rs` | 614 | 34467 | 9.8k | 185 | 9 | P |
| 17 | `crates/rustmlx/src/tokenizer/mod.rs` | 778 | 34063 | 9.7k | 173 | 6 | W |
| 18 | `crates/rustmlx/src/moe.rs` | 608 | 29487 | 8.4k | 278 | 8 | W |
| 19 | `crates/rustmlx/tests/model.rs` | 484 | 25443 | 7.3k | 169 | 7 | P |
| 20 | `crates/kernels/src/msl/attention.metal` | 461 | 24980 | 7.1k | 134 | 0 | W |
| 21 | `crates/rustmlx/src/fuse.rs` | 560 | 24249 | 6.9k | 182 | 2 | W |
| 22 | `crates/rustmlx/tests/hf_to_gguf.rs` | 438 | 23840 | 6.8k | 252 | 14 | P |
| 23 | `crates/rustmlx/src/alloc.rs` | 542 | 23813 | 6.8k | 153 | 2 | W |
| 24 | `docs/EVAL.md` | 385 | 26455 | 6.6k | 277 | 3 | P |
| 25 | `crates/rustmlx/examples/eval_ppl/metrics.rs` | 584 | 22920 | 6.5k | 124 | 0 | W |
| 26 | `crates/reference/src/gguf.rs` | 536 | 22825 | 6.5k | 131 | 0 | W |
| 27 | `crates/rustmlx/src/tokenizer/unicode_tables.rs` | 238 | 22207 | 6.3k | 109 | 0 | S (generated) |
| 28 | `crates/rustmlx/src/gguf_quantize.rs` | 481 | 22202 | 6.3k | 164 | 4 | W |
| 29 | `crates/rustmlx/tests/flash_attention.rs` | 483 | 22074 | 6.3k | 222 | 2 | P |
| 30 | `crates/kernels/src/msl/gguf.metal` | 447 | 21882 | 6.3k | 129 | 0 | W |

"longest" is the longest line in bytes; ">140" counts lines over 140 characters (reported,
not enforced: there is no rustfmt width in this repo). Ranks 31–47 are 4.5–6.3k tokens
(`grad.rs`, `kernels/src/lib.rs`, `probe.rs`, `json.rs`, `imatrix.rs`, the other `.metal`
files, `tokenizer/gguf.rs`, mid-size tests); everything else is under 4.5k.

Fixtures (exempt, search them): the three `gguf_tok_*_cases.json` files are 387–405 KB
(~110k tokens each); the five `tokenizer_*_cases.json` and five `tokenizer_*.json` files are
**one line** of 13–199 KB each, which a file-reading tool truncates at the first 2000
characters, so read them with `grep -o` or a JSON tool, never a plain read.
`hf_metadata_cases.json` (121 KB) and `peft/reference_logits.json` (80 KB, 3067-byte lines)
likewise. The generated tables carry a `// @generated by scripts/...` header already.

## Thresholds

| class | target (write to this) | hard cap (policy test) |
|---|---|---|
| Rust source: `.rs` under `src/` and `examples/`, scripts | ≤ 600 lines and ≤ 25 KB (~7k tokens) | 750 lines / 36 KB (~10k tokens) |
| Metal shaders (`.metal`) | ≤ 500 lines and ≤ 25 KB (~7k tokens) | 650 lines / 34 KB (~9.5k tokens) |
| integration tests (`crates/*/tests/**`, incl. `support/`) | ≤ 650 lines and ≤ 35 KB (~10k tokens) | 800 lines / 44 KB (~12.5k tokens) |
| docs (`docs/**/*.md`, `README.md`) | ≤ 600 lines and ≤ 25 KB (~6k tokens) per file, as advice | none: exempt from the policy test (a long doc is allowed; split it when it stops being readable) |
| any non-exempt file | lines ≤ 140 characters where practical | no line over 2000 bytes |
| test fixtures (`crates/*/tests/fixtures/**`) | exempt: data, searched | exempt |
| generated files (`@generated` in the first 3 lines) | exempt: regenerate, do not edit | exempt |

Reasons:
- **Target 600 lines / 25 KB**: one read returns the whole file with room to spare; ~7k
  tokens is ~3.5% of a 200k context, so ten files plus a diff stay under half of it. 600
  lines is also where a Rust module in this codebase naturally holds one topic (the median
  source file here is about 190 lines; the well-factored ones, `alloc.rs`, `fuse.rs`, `kernels/src/lib.rs`,
  are 530–560).
- **Hard cap 1000 lines / 45 KB**: twice the target, still one read (well under 2000 lines),
  ~13k tokens. A cap that every current healthy file passes with margin, so it only fires on
  files that genuinely need splitting. Both limits apply because line length varies: 1000
  short lines can be 20 KB, 1000 long ones 60 KB.
- **Tests get 1.2–1.3x**: a test file is read by test name, plus its helpers at the top; it is
  rarely read whole. But helpers and the test that uses them should fit one read.
- **Docs by bytes only**: prose lines vary from 10 to 300 characters, so line counts mean
  little. Docs are read by section, but an agent told "read FP_CONTRACT.md" reads all of it:
  94 KB is 23k tokens before any code.
- **Unit tests count toward their source file.** Large `#[cfg(test)] mod tests` blocks move to
  a sibling `foo/tests.rs` (declared `#[cfg(test)] mod tests;`). The policy treats a file named
  `tests.rs` as test code throughout (`non_test_lines`), so the `reference::ops` rule does not
  misfire on test arithmetic moved out of `reference` files.

## The enforcement

`files_stay_within_size_caps` in `crates/policy/tests/size_caps.rs` (runs in `make check`):
- a file not on the list must be within its class's hard cap;
- the `OVERSIZED` list (the ratchet) names the files that were over their cap when the cap
  was introduced, each with its (lines, bytes) at that time as a ceiling. A listed file may
  not grow past its ceiling. When it shrinks by 50 lines or 2 KB, the test asks for the
  ceiling to be lowered; when it is under the cap, it asks for the entry to be removed;
- no line over 2000 bytes in any non-exempt file;
- `size_scanner_sees_the_workspace` checks the scan is not vacuous (classes, exemptions).

The ratchet list at introduction (9 files): `eval.rs` 2278 / 116170, `array.rs` 1377 / 62498,
`hf_to_gguf/metadata.rs` 1088 / 46137, `lora.rs` 1085 / 52082, `reference/src/gguf_quant.rs`
1069 / 47483, `tests/lora.rs` 1331 / 71885, `FP_CONTRACT.md` 1092 / 93924, `ROADMAP.md`
853 / 64863, `QUANTIZE.md` 743 / 50896.

**In-flight merges.** The agents now editing `eval.rs` and `array.rs` will grow them past
their ceilings. Whoever merges such a branch raises that file's ceiling in `OVERSIZED` to the
merged size in the merge commit (one line, visible in review), and the split below then
removes the entry. Do not raise a ceiling for any other reason: split instead.

## Split plans, most valuable first

Common rules for every Rust split:
- **Keep the root file's path.** `foo.rs` stays the module root and the new pieces go in
  `foo/` (Rust 2018 layout, as `hf_to_gguf.rs` + `hf_to_gguf/metadata.rs` already do).
  Paths cited in docs, comments and the policy test stay valid and `git blame` of the
  remaining lines is kept.
- **Privacy**: child modules see their parent's private items, so helpers that stay in the
  root need no change. An item moved into a child and used by the root or a sibling becomes
  `pub(super)`. Items already `pub(crate)` or `pub` keep their paths through a re-export in
  the root (`pub(crate) use schedule::NodeEncoder;`, `pub use config::LoraConfig;`), so no
  caller changes.
- **Inherent impls split freely**: `impl Array { ... }` blocks may live in any module of the
  crate; a method keeps its visibility and its public path.
- **Moves only**: no renames, no behaviour change, no reformatting in the same commit.

### 1. `crates/rustmlx/src/eval.rs` (2278 lines, 33k tokens): wait for all three agents

The single largest cost: every scheduler, fusion, kernel-dispatch or CPU-reference change
reads it. Structure today: module rules and the public API (`eval`, `EvalOptions`,
`eval_with`, `graph_stats`) 1–90; `level_order` / `topo_order` 94–148; the scheduler
(`OpenBatch`, `NodeEncoder`, `InFlight`, Drop impls) 149–340; counters and profiling
(`DISPATCHES`, `BARRIERS`, `GPU_NANOS`, `PROFILE*`, `IN_PLACE_WRITES`, `COMMAND_BUFFERS`,
`profile_flush`, `prim_label`) 342–410; `GpuBatch` 411–454; `storage_of` and `run` (the loop)
455–626; `liveness` 627–677; fusion regions and the plan cache (`RegionSpec`, `plan_regions`,
`PLAN_CACHE`, `plan_cache_stats`, `clear_plan_cache`, `run_region`) 678–922; `commit`, `flush`
923–960; dispatch constants and parameter builders (`ATTN_*`, `QMV_*`, `QMM_SMALL_MAX_M`,
`attn_params`, `qmatmul_params`, `matmul_params`, `dims_u32`, `strides_i64`, `binary_kernel`,
`unary_kernel`) 961–1098; **`encode_gpu`, one 600-line match** 1099–1705; `matmul_wt_cpu`,
`encode_argsort` 1706–1795; **`run_cpu`, a 310-line match** 1796–2118; tests 2119–2278.

Target layout (root keeps its path):
- `eval.rs` (~420): docs, public API, `topo_order`, `level_order`, `run`, `storage_of`,
  `commit`, `flush`, `mod` declarations and re-exports.
- `eval/schedule.rs` (~420): batch constants, `OpenBatch`, `NodeEncoder`, `InFlight`,
  `GpuBatch`, `buffer_addr`, the counters and profiling statics, and the scheduler tests
  (2119–2251). `NodeEncoder` is used by `moe.rs` and `flash.rs` as `crate::eval::NodeEncoder`
  and the counters by `lib.rs`: re-export them `pub(crate)` from `eval.rs`.
- `eval/plan.rs` (~310): `liveness`, regions, the plan cache, `run_region`, and
  `plan_cache_tests`. Done (with `eval/order.rs`: `topo_order`, the level order and the
  shared node positions); `run_region` was already in `eval/region.rs`.
- `eval/params.rs` (~140): the dispatch constants and parameter/kernel-name builders
  (`attn_params`, `matmul_params` are used outside: re-export).
- `eval/gpu.rs` (~680): `encode_gpu` and `encode_argsort` (phase A, a pure move).
- `eval/cpu.rs` (~340): `run_cpu`, `matmul_wt_cpu`, `bits_of`, `f32_of`.

Phase B (separate commit, same session): turn `encode_gpu` and `run_cpu` into thin dispatch
matches whose arms call per-family functions, moved verbatim with their locals as parameters,
following the existing `crate::moe::encode_gpu` / `crate::flash::run_cpu` pattern:
`eval/gpu/{elementwise.rs (Binary, Compare, Where, Unary/Copy/Cast, SwiGlu, Reduce, Softmax,
norms), index.rs (TakeAlongLast, Scatter*, Concat, WriteSlice, TakeRows, GatherLast,
InvertPermutation, Cumsum, Argsort), attention.rs (Rope, the three Attention arms),
quant.rs (Dequantize, QMatmul, GgufDequantize, GgufMatmul, Matmul, Random)}` and the same
families under `eval/cpu/`. This is what separates the quant, attention and scheduler
agents' future edits.

Policy: `raw_compute_encoder_confined_to_the_scheduler` already accepts `eval.rs` and
`eval/**` (same allowed lines), and `node_encoder_has_no_trait_impls` scans all runtime
sources, so both follow the code. Conflict hotspots now: the quant and GGUF arms and
`qmatmul_params` (f32-dequant/split-K), new `Prim` arms in both matches (hybrid attention).
Effort: phase A 2 h, phase B 2–3 h.

### 2. `docs/FP_CONTRACT.md` (94 KB, 23k tokens): after the agents (they add sections)

New semantics go here before code, so every agent reads it; today that is 23k tokens.
Split into an index plus one file per area, in `docs/fp-contract/` (not `docs/contract/`,
which would sit next to the unrelated user guide `docs/contract.md`):
- `FP_CONTRACT.md` (~16 KB) keeps the always-relevant core: intro, Tiers, Compilation, f32
  arithmetic, NaN, Transcendentals, Conversions, Dtypes, Reductions, Rules for future ops, Not
  promised, Test obligations, Running; then **one `##` heading per moved section, with the
  same title, a one-line summary and a link**. Every existing citation (about 60, in the form
  `docs/FP_CONTRACT.md "LoRA"`, `"Sampling"`, `"Mixture of experts"`, `"GGUF quantisation"`,
  `"Sign, selection and comparison ops"`, `"Autodiff"`) still resolves, with no code edits.
- `fp-contract/ops.md` (~6 KB): Softmax and norms, Matmul, RoPE, bf16/f16 model path, Sign,
  selection and comparison ops.
- `fp-contract/attention.md` (~8 KB): Attention, Flash attention.
- `fp-contract/quant.md` (~19 KB): Quantised matmul, GGUF quantisation (decode).
- `fp-contract/gguf-quantiser.md` (~14 KB): GGUF quantisation, encoder.
- `fp-contract/fusion-autodiff.md` (~6 KB): Fusion, Autodiff.
- `fp-contract/lora.md` (~15 KB), `fp-contract/sampling.md` (~8 KB), `fp-contract/moe.md`
  (~8 KB). New areas (linear attention, KV quantisation) get their own file.
Links to update: `README.md` and `docs/developing.md` ("New semantics go into FP_CONTRACT.md":
add "the index, or the area file it links to"), `docs/contract.md` (2), `docs/lora.md` (2),
`docs/moe.md`, `docs/inference.md` (4). In-section links between areas (e.g. LoRA citing
Autodiff) become relative links. Effort: 1 h.

### 3. `crates/rustmlx/src/array.rs` (1377 lines, 18k tokens): after the hybrid agent

The public `Array` API in one `impl` (96 `pub fn`s). Layout today: types (`Device`, `Prim`,
`ReduceOp`, `State`, `Node`, `ViewKind`), `Array`, `invalid`, `or_panic`, core constructors
(`new`, `op`, `view`, `pending`) 1–245; construction, metadata, device 246–346; views 347–512;
compute ops 513–863; sorting, gathers, prefix sums 864–976; `write_slice`, `donatable`
977–1017; layers (swiglu, softmax, norms, matmul, rope, attention, dequantize,
quantized_matmul) 1018–1318; evaluation 1319–1353; operator traits 1354–1377.
- `array.rs` (~420): types, `Array`, core constructors, construction, metadata, device,
  evaluation, operator traits.
- `array/views.rs` (~170): transpose … astype.
- `array/elementwise.rs` (~170): `try_binary`, `unary_op`, neg … clamp, compare, where,
  logsumexp / log_softmax (`lse_shift`), relu, exp.
- `array/reduce.rs` (~160): `*_axes`, `reduce_axes`, `sum_to_shape`, `require_float`,
  `axis_last`, `try_reduce`, sum / mean / max / argmax.
- `array/index.rs` (~170): take/scatter along last, `scatter_add_rows`, `cross_entropy`,
  sorting, gathers, cumsum, `write_slice`, `donatable`.
- `array/layers.rs` (~300): swiglu … quantized_matmul with `check_param`, `check_quant`.
Private helpers used across the new files (`unary_op`, `reduce_axes`, `axis_last`,
`along_axis`, `check_sortable`) become `pub(super)`; `new`, `view` stay in the root and need
nothing. Hotspot: the `Prim` enum and new op constructors (hybrid attention). Effort: 1 h.

### 4. `crates/rustmlx/tests/lora.rs` (1331 lines, 20k tokens): done

Done: `tests/lora/main.rs` 232 lines / 9.0 KB, `identity.rs` 82 / 4.5 KB, `loss_grad.rs` 205 /
10.9 KB, `training.rs` 62 / 3.5 KB, `files.rs` 246 / 15.3 KB, `batching.rs` 369 / 20.4 KB,
`real.rs` 149 / 8.4 KB. Test names gain their module prefix (`identity::...`).

Becomes a directory test crate, `tests/lora/main.rs`, so the binary stays `lora`
(`cargo test --test lora` unchanged):
- `main.rs` (~230): the crate attributes and doc, the synthetic-model helpers (`Kind`,
  `synth`, `config`, `q*_blocks`, `build*`, `bits`, `logits`, `all_modules`, `randomise_b`),
  `mod` lines.
- `identity.rs` (B = 0, 227–307), `loss_grad.rs` (308–511), `training.rs` (512–572),
  `files.rs` (save / load, malformed adapters, PEFT config semantics: 573–789, 869–893),
  `batching.rs` (894–1247, 1318–1331), `real.rs` (the two `#[ignore]` real-model tests).
Each module starts `use super::*;`. Effort: 40 min.

### 5. `crates/rustmlx/src/lora.rs` (1085 lines, 15k tokens): done

Public module (`rustmlx::lora::*`), used by `nn.rs` only through `Module`, `LoraAdapter` and
`adapt_all`, all kept by re-exports, so the in-flight `nn.rs` edits do not conflict.
- `lora.rs` (~60): module docs, `WEIGHTS_FILE`, `CONFIG_FILE`, `PEFT_PREFIX`, re-exports.
- `lora/config.rs` (~390): `Module`, `Targets`, `LoraConfig` with patterns, validation, JSON.
- `lora/adapter.rs` (~240): `LoraLayer`, `adapt_all` (`pub(crate)`), `LoraAdapter`, save/load,
  `parse_name`.
- `lora/train.rs` (~420): `completion_mask`, `loss`, `Batch`, `batch_nll_sum`, `batch_loss`,
  `StepStats`, `LoraTrainer`, `base_arrays`.
Effort: 40 min.

### 6. `crates/reference/src/gguf_quant.rs` (1069 lines, 14k tokens): done

Done: root 462 lines / 19.5 KB, `weighted.rs` 212 / 8.2 KB, `tests.rs` 403 / 18.5 KB.

663 lines of encoders, 406 of unit tests.
- `gguf_quant/tests.rs` (406): the test module, verbatim (`#[cfg(test)] mod tests;`). The
  tests use `.sqrt()` / `.powi()` on f64; the policy's `tests.rs` rule keeps that legal.
- `gguf_quant/weighted.rs` (~205): the imatrix-weighted Q4_K / Q5_K encoders (346–551,
  `make_qkx3`, `make_qp`, `quantize_q45_k_weighted`).
- root (~460): entry points, Q8_0, Q5_0, Q4_K / Q5_K, Q6_K.
Effort: 20 min.

### 7. `crates/rustmlx/src/hf_to_gguf/metadata.rs` (1088 lines, 13k tokens): done

Done: root 260 lines / 12.1 KB, `names.rs` 261 / 9.4 KB, `yaml.rs` 443 / 17.4 KB, `tests.rs`
140 / 7.3 KB.

- `metadata.rs` (~240): `unsup`, `Meta`, the model-card readers, `name_metadata`.
- `metadata/names.rs` (~260): Python `str.title` emulation, `size_label`,
  `model_id_components` (30–286).
- `metadata/yaml.rs` (~440): the YAML front-matter subset (287–723).
- `metadata/tests.rs` (~140).
Effort: 30 min.

### 8. `docs/ROADMAP.md` (65 KB, 16k tokens): after the agents

Half of it is history and measurements. Keep in `ROADMAP.md` (~25 KB): the rules, "Very
important" with its open items, MoE open issues and attach notes, Portability, the Later
items. Move:
- `docs/PERFORMANCE.md`: "Performance analysis" (17 KB) and the decode / prefill speed logs,
  the one source of truth for measurements. Cited by `kernels/src/lib.rs` (42),
  `msl/quant.metal` (115), `eval.rs` (92, 154), `metal/src/lib.rs` (27),
  `docs/inference.md` (66, 108).
- `docs/roadmap-history.md`: "Done" and Phases 2–6 (confirm each is done with the owner
  first; open sub-items stay in ROADMAP).
Leave a stub `###` heading with a link where each moved, cited section was, so the citations
in in-flight files (`eval.rs`, `quant.metal`) stay valid until they are edited anyway.
Existing dangling citation to fix: `ROADMAP.md, "Quantiser"` (QUANTIZE.md 351, 526;
PLAN_NEXT.md 66) names a bullet, not a heading. Effort: 45 min.

### 9. `crates/rustmlx/src/hf_to_gguf.rs` (891 lines, 44 KB, 1 KB under the cap): done

Done: root 373 lines / 16.8 KB, `tokenizer.rs` 359 / 19.0 KB, `tensors.rs` 182 / 9.5 KB.

- root (~360): `HfArch`, options, `hparams`, tensor naming, `convert_hf_dir`,
  `lossless_outtype`, tests.
- `hf_to_gguf/tokenizer.rs` (~350): pre-tokenizer hash, added tokens, `tokenizer_metadata`,
  `special_vocab` (301–650).
- `hf_to_gguf/tensors.rs` (~175): `Conversion`, `permute_rows` (651–824).
Effort: 30 min.

### 10. `crates/rustmlx/tests/gguf_quant.rs` (852 lines) and `tests/gguf.rs` (784): done

Done (`gguf_quant`): `tests/gguf_quant/main.rs` 28 lines / 1.1 KB, `decoder.rs` 236 / 11.0 KB,
`blocks.rs` 128 / 5.9 KB (with `w32`, `check_def`), `synthetic.rs` 279 / 15.0 KB, `real.rs` 214 / 9.8 KB.
Done (`gguf`): `tests/gguf/main.rs` 20 lines / 0.7 KB, `header.rs` 230 / 11.7 KB, `models.rs` 373 /
18.3 KB, `quantised.rs` 225 / 10.5 KB.

- `tests/gguf_quant/main.rs` + `decoder.rs` (the independent decoder, 22–256),
  `blocks.rs` (generators, 257–366), `synthetic.rs` (367–642), `real.rs` (643–852 with
  `mini_gguf`).
- `tests/gguf/main.rs` (helpers) + `header.rs` (1–246), `models.rs` (247–613),
  `quantised.rs` (614–784); `#[path = "../support/gguf_writer.rs"]` from `main.rs`.
Effort: 30 min each.

### 11. `crates/rustmlx/src/gguf.rs` (987 lines, 40 KB): done

Done: root 473 lines / 15.9 KB (with `parse_header`, which stays in the root), `parse.rs` 231 /
10.2 KB, `model.rs` 299 / 14.3 KB. `ROADMAP.md`'s "loader mapping in `gguf.rs`" still resolves
(the module root; the mapping is `gguf/model.rs`), left as is: ROADMAP is at its ceiling.

- root (~430): `GgmlType`, `Value`, `ArrayValue`, `TensorInfo`, `Header`, `parse_header`,
  `Gguf` (the reader), tests.
- `gguf/parse.rs` (~235): `Cursor`, `read_*`, `parse` (340–573).
- `gguf/model.rs` (~280): `load_model`, `hf_name`, `unpermute_*`. `Arch`, `RopeScaling`,
  `ModelConfig` and `model_config` live in `gguf/config.rs` (~420; a new architecture edits
  that file: wait if one is in flight). `grammar/mod.rs` (~340) keeps `GrammarSession`; the draft
  probe is in `grammar/draft_probe.rs` and the keep-mask helpers in `grammar/keep_mask.rs`.

### 12. `crates/metal/src/lib.rs` (865 lines, 38 KB): done

Done: `lib.rs` 290 lines / 12.1 KB (with the unit tests and every `Send`/`Sync` impl, HostMem's
included), `device.rs` 162 / 7.2 KB, `compile.rs` 94 / 3.6 KB, `buffer.rs` 187 / 8.7 KB,
`command.rs` 163 / 7.5 KB.

- `lib.rs` (~270): crate docs and the thread-safety audit, `mod`s, `Error`, `Pod`, the
  `handle!` macro and the handle types, every `unsafe impl Send/Sync` (the audit stays next to
  them).
- `device.rs` (~150): `impl Device`, `MTLSize`, `ResourceOptions`.
- `compile.rs` (~90): `LanguageVersion`, `MathMode`, `CompileOptions`, `Library`, `Function`,
  `ComputePipeline` impls.
- `buffer.rs` (~190): `impl Buffer`, `HostMem` and its Drop.
- `command.rs` (~160): `CommandQueue`, `CommandBuffer`, `ComputeEncoder` impls.
`handle!` is a `macro_rules!`: it must stay above the `mod` lines. `unsafe` stays legal in all
of `crates/metal/src/` and `objc_msgSend` stays in `objc.rs`. Effort: 45 min.

### 13. `crates/rustmlx/src/tokenizer/mod.rs` (778 lines, 34 KB): done

Done: `mod.rs` 385 lines / 17.2 KB, `pretokenize.rs` 198 / 7.1 KB, `load.rs` 213 / 10.6 KB.

- `mod.rs` (~330): `Tokenizer`, encode, BPE, decode, tests.
- `tokenizer/pretokenize.rs` (~250): `Classes`, patterns, `byte_chars`, `in_table`, `split`.
- `tokenizer/load.rs` (~200): `from_json`, `post_processor`.
Effort: 30 min.

### 14. `crates/rustmlx/src/nn.rs` (805 lines) and `moe.rs` (608 lines, 29 KB): `nn.rs` done

Done (`nn`): root 149 lines / 6.7 KB, `weights.rs` 99 / 4.5 KB, `layers.rs` 284 / 12.5 KB,
`model.rs` 412 / 21.8 KB.

Re-measure first: the KV-cache agent may move `KvCache` out and the hybrid agent adds layers.
`nn.rs` → root (`Config`, `Quantization`, re-exports), `nn/weights.rs`, `nn/layers.rs`
(`Linear` … `Block`), `nn/model.rs` (`LlamaModel`). `moe.rs` → root (routing, `Experts`,
`SparseMoe`) and `moe/ops.rs` (the `Array` methods, `encode_gpu`, `run_cpu`, `vjp`, 43–387).
Effort: 45 min + 20 min.

### 15. `docs/QUANTIZE.md` (51 KB): done

Done: `QUANTIZE.md` 25.1 KB, `QUANTIZE_SAFETENSORS.md` 13.9 KB (the section and its measurements),
`QUANTIZE_MEASUREMENTS.md` 13.2 KB (Measurements, Reproducing). `QUANTIZE.md` keeps a stub heading
with a link for each moved section, so the `FP_CONTRACT.md` citations ("mutants in
docs/QUANTIZE.md") resolve unchanged; the safetensors citations in code and `PLAN_NEXT.md` point
at the new file.

- `QUANTIZE.md` (~25 KB): sources, algorithms, determinism, type rules, Q5, imatrix.
- `docs/QUANTIZE_SAFETENSORS.md` (~14 KB): "Safetensors input" and its measurements. Cited by
  `hf_to_gguf.rs` 5, `hf_to_gguf/metadata.rs` 12, `examples/quantize.rs` 17,
  `tests/hf_to_gguf.rs` 5, `PLAN_NEXT.md` 60.
- `docs/QUANTIZE_MEASUREMENTS.md` (~13 KB): Measurements, Reproducing. Cited by
  `FP_CONTRACT.md` 581, 599 (mutants).
Effort: 30 min.

### Not over the target, no action

`json.rs` (524 lines, 19 KB), `alloc.rs`, `fuse.rs`, `kernels/src/lib.rs`, every other source
file, and `tests/gguf_quantize.rs` (614 lines, 34 KB; split by its section comments if it
grows). `docs/EVAL.md` (26 KB) is at the doc target. `PLAN_NEXT.md` line 6 (1506 bytes)
should be wrapped when next edited.

### MSL sources

No `.metal` file is over the target in lines; `attention.metal` is at the byte target
(24,980). If it grows (linear attention should get its own file instead), split the decode
path (1–170: `RxAttnParams`, `rx_round`, `rx_attn_score`, decode kernels) from the tiled
prefill (171–458) as `attention_prefill.metal`. Constraints:
- `kernels::SOURCES` is concatenated in order after the prelude into one library: a new piece
  goes right after the file it depends on. The prefill uses the matmul core and
  `flash_attention.metal` uses `RxAttnParams` and `rx_round`, so the order is `matmul`,
  `attention`, `attention_prefill`, `flash_attention`.
- Generated (fused) kernels compile only `GENERATED_DEPS` (`dtype`, `math`, `reduce`,
  `matmul`, `elementwise`) with `RX_GENERATED` defined. Splitting one of those means adding
  every piece to `GENERATED_DEPS`, in order, or fused kernels lose their templates; keep
  instantiations going through `RX_INSTANTIATE` (a no-op under `RX_GENERATED`, defined in
  `dtype.metal`, which must stay first).
- The MSL policy check scans every file in `msl/`, so new files are covered.

## Splits of files that had reached their cap (2026-12)

Files within 3% of a cap were split by topic, move-only, one commit per file:

| was | now |
|---|---|
| `moe/dispatch.rs` (35.7 KB) | `moe/dispatch.rs` (GPU stream, 21.8 KB) + `moe/cpu.rs` (CPU reference stream: `run_cpu`, `par_map`, the GELU twin, 14.1 KB) |
| `tokenizer/wordpiece.rs` (750 lines) | `tokenizer/wordpiece.rs` (normalise / pre-tokenise / encode / decode, 301 lines) + `tokenizer/wordpiece_load.rs` (`from_hf_json`, `from_gguf_header`, HF config parsers, 457 lines) |
| `serve/router.rs` (749 lines) | `serve/router.rs` (state and lifecycle) + `serve/router/http_api.rs` (`/v1/models`, `/health`, `/models/load|unload` handlers) |
| `examples/serve.rs` (35.6 KB) | `examples/serve/main.rs` (`run_cli`) + `examples/serve/cli.rs` (help text, small helpers) |
| `examples/steer_poc.rs` (35.7 KB) | `examples/steer_poc/main.rs` + `examples/steer_poc/args.rs` (`Mode`, `Args`, help, `parse_args`) |
| `docs/CLI_REFERENCE.md` (41.8 KB) | `docs/CLI_REFERENCE.md` (33.5 KB, §4 is now a pointer) + `docs/CLI_QUANTIZE.md` (imatrix and quantize flags and API, 8.8 KB) |
| `qwen4/qsa.rs` (745 lines) | `qwen4/qsa.rs` (indexer and `QsaSelection`, 487 lines) + `qwen4/qsa_sparse.rs` (`sparse_gqa_attention*`, the `SPARSE_*_Q_TILE` constants, 264 lines; re-exported by `qwen4.rs`) |
| `kvcache.rs` (736 lines) | `kvcache.rs` (607 lines) + `kvcache/commit.rs` (`commit*`, `graph_undo`, `restore_graph_undo`, 137 lines) |
| `qwen4/mtp_batch.rs` (728 lines) | `qwen4/mtp_batch.rs` (populate / 1-token step, 428 lines) + `qwen4/mtp_batch/propose.rs` (`propose_draft_batch`, 309 lines) |
| `tests/moe_lora.rs` (729 lines) | `tests/moe_lora/main.rs` (helpers) + `basic.rs`, `expert_lora.rs`, `mixed.rs`, `batched_shared.rs`; test names gain the module prefix |
| `tests/fast_t1_moe_attn.rs` (784 lines) | `tests/fast_t1_moe_attn/main.rs` + `moe.rs`, `attention.rs`, `kernels.rs` |
| `tests/inkling2.rs` (781 lines) | `tests/inkling2/main.rs` (synthetic GGUF writer) + `primitives.rs`, `loop_and_refusals.rs`, `adapters.rs` |
| `crates/policy/tests/policy.rs` (799 lines) | `policy.rs` (667 lines) + `size_caps.rs` (the size policy and `OVERSIZED`, 164 lines) |

The two examples are still pulled into the `rustmlx` binary by `#[path]` in `src/bin/rustmlx.rs`
(now pointing at `.../main.rs`), the same layout as `examples/abliterate/`.

## Sequencing

**Now** (nobody is editing these; each is independent; in this order):
`reference/src/gguf_quant.rs` (6), `hf_to_gguf/metadata.rs` (7), `tests/lora.rs` (4),
`lora.rs` (5), `hf_to_gguf.rs` (9), `tests/gguf_quant.rs` + `tests/gguf.rs` (10),
`metal/src/lib.rs` (12), `tokenizer/mod.rs` (13), `QUANTIZE.md` (15), `gguf.rs` (11).
About 6 h; removes 5 of the 9 ratchet entries.

**Status (2026-12):** all of these are done (`lora.rs` with LoRA on hybrids: `lora/config.rs`,
`adapter.rs`, `train.rs`; `base_arrays` stayed with the adapter). The `OVERSIZED` list is now `eval.rs`, `array.rs`,
`FP_CONTRACT.md` and `ROADMAP.md` (`kvcache.rs` left it with the KV agent's split).

**After the in-flight agents merge** (f32-dequant/split-K, hybrid linear attention, KV cache):
`eval.rs` (1), `array.rs` (3), `FP_CONTRACT.md` (2), `ROADMAP.md` (8), `nn.rs` / `moe.rs`
(14), then `attention.metal` if needed. About 8 h. Do `eval.rs` with no other branch open on
it, and re-derive its line ranges from the merged file (the numbers above are for `01e227c`).

## Checklist for the restructuring agent

1. One file per commit; start from a clean, up-to-date main and run `make check` first.
2. Move code verbatim: no renames, no reformatting, no behaviour change. Phase-B style
   extractions (match arms into functions) are their own commit.
3. Keep every `pub` path: re-export moved public items from the root (`pub use`), and
   `pub(crate)` items with `pub(crate) use`. Make cross-sibling private items `pub(super)`,
   nothing wider.
4. Keep the root file's path; put pieces in `foo/`. Unit tests over ~150 lines go to
   `foo/tests.rs` as `#[cfg(test)] mod tests;`.
5. Keep each piece under the target (600 lines / 25 KB), and never add a file to `OVERSIZED`.
6. When a split brings a listed file under its cap, delete its `OVERSIZED` entry in the same
   commit; if it only shrank, lower its ceiling.
7. Docs: leave a heading with a link where a cited section moved; grep for the doc name and
   the section title (`grep -rn 'FP_CONTRACT.md "LoRA"'`) and update or keep each citation.
8. `make check` after each file (clippy with every rule denied, the policy, the full suite);
   for an MSL split also `cargo run --release -p kernels --bin fpcheck`.
9. Commit message: `Split <file> into <pieces> (moves only)`, listing the new files.
