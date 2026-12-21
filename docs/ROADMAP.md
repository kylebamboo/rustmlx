# Roadmap

Target: a small Llama-style model running end to end on the GPU, bit-identical to the CPU
reference (T2), with zero external crates. M3 first.

Rules for every phase:
- No new primitive without a `reference` twin and a test that fails if the bits differ.
- Library APIs, training, and the test suite default to T2 (`ExecMode::Exact`); production inference CLIs default to T1 (`ExecMode::Fast`) with `--exact` / `--t2` routing to T2.
- Re-run `fpcheck --full` after every macOS/Xcode update before trusting results.
- Scope discipline: if a small Llama forward + decode doesn't need it, it waits.
- Engineering rules: see [developing.md](developing.md#engineering-rules) (enforced by workspace lints).

## Status at a glance

The four capabilities that make rustmlx a practical alternative to llama.cpp are shipped. Details,
tests and measurements live in the history ([index](roadmap-history.md)):

| Area | Status | History |
|------|--------|---------|
| Phases 0–6 (FP contract, array runtime, primitives, attention, I/O, fusion + autodiff, pool) | done | [Phases 0–6](roadmap-history.md#done) |
| The four capabilities (quant compatibility, training, long context & serving, speed) | done for the original three flagship models (within 1.27x of llama.cpp at ~14k context); the 0.4.0 matrix shows where it still trails, see [0.4.0](#shipped-in-040) and [What remains](#what-remains-prioritised) | [table and order](roadmap-history.md#from-exact-runtime-to-practical-alternative) |
| 1. GGUF: 25 types, multi-shard, tokenizers, native quantiser + `imatrix` | done; gaps [below](#open-items-within-the-shipped-capabilities) | [GGUF](roadmap-history-capabilities.md#gguf-item-1-file-config-tokenizer-quantised-types-quantiser) |
| 2. LoRA / QLoRA / DoRA / IA³ / DPO / full fine-tune | done | [LoRA / QLoRA](roadmap-history-capabilities.md#lora--qlora-item-2) |
| 3. Long context: KV modes, window + sinks, chunked prefill | done; open issues [below](#open-items-within-the-shipped-capabilities) | [Long context](roadmap-history-capabilities.md#long-context-item-3), [q8 log](roadmap-history-capabilities.md#long-context-v1-kv-cache--q8-quality-log) |
| Mixture of experts v1 (+ expert LoRA) | done | [MoE v1](roadmap-history-capabilities.md#mixture-of-experts-v1-frozen-experts-done), [moe.md](moe.md) |
| Waves 2–6: IQ3, Mixtral/Phi-4, BERT, C/Python ABI; Qwen4, Gemma 4, Inkling 2, Llama 4; serve; MLA; speculative decoding; router | done | [Wave 2](roadmap-history.md#wave-2-iq3-quants-mixtral--phi-4-bert--wordpiece-and-c11--python-bindings-done), [3–4](roadmap-history.md#wave-34-new-architectures-steering-multi-slot-http-serving--14x-kernel-sprint-done), [5](roadmap-history.md#wave-5-t1-qmv-split-native-mla-deepseek2--glm-47-flash--glm-53-speculative-decoding--shader-lint-done), [6](roadmap-history.md#wave-6-serving-parity-niche-gguf-quants--multi-model-router-done), [MLA](roadmap-history.md#native-mla-multi-head-latent-attention--done) |
| Dual-mode execution (T1 `ExecMode::Fast` / T2 `--exact`) | shipped | [Dual-mode](roadmap-history.md#dual-mode-execution-t1-fast-vs-t2-exact) |
| Hybrid linear attention (Qwen3.5) v1 | done; open issues in [LINEAR_ATTENTION.md](LINEAR_ATTENTION.md) | [Hybrid](roadmap-history.md#hybrid-linear-attention-qwen35-v1-done) |
| Benchmark logs, T2-safe kernel rounds | — | [PERFORMANCE.md](PERFORMANCE.md) |

## Shipped in 0.4.0

Details in [CHANGELOG.md](../CHANGELOG.md); numbers in [PERFORMANCE_MATRIX.md](PERFORMANCE_MATRIX.md) and [QUANT_MATRIX.md](QUANT_MATRIX.md).

- **Models:** Mistral Small 4 (119B-A6B, with HF conversion), Muse Glimmer 1.5, gpt-oss (MXFP4, Harmony template, `gpt-4o` pre-tokenizer), Nemotron-H (Nemotron-3 Nano), Kimi-Linear, Nanbeige4.3 (looped), MiniCPM5-15B-A2.5B.
- **Vision:** `--mmproj` for Qwen4, Gemma 4, Mistral Small 4, Muse Glimmer 1.5; zero-crate JPEG, PNG, GIF, BMP and WebP (lossy and lossless) decoders ([VISION.md](VISION.md)).
- **Tool calling:** parity with llama-server across the Gemma 4, DeepSeek, GLM, Mistral, Muse, Inkling 2, Kimi, MiniCPM and Harmony families ([SERVE_TOOLS_PARITY.md](SERVE_TOOLS_PARITY.md)).
- **Quant layouts and loading:** interleaved in-memory rows for Q4_K, Q5_K, Q6_K and Q4_0 with new decode kernels ([QUANT_LAYOUT.md](QUANT_LAYOUT.md)); Q4_K zero-copy from the mapped file ([MAPPED_WEIGHTS.md](MAPPED_WEIGHTS.md)); inline GGUF repack on a parallel pool; streaming HF to GGUF to quantised output in one pass ([CLI_QUANTIZE.md](CLI_QUANTIZE.md)).
- **Speed:** MLA matrix decode kernel (GLM-4.7-Flash +30% at 32k), Qwen4 prefill (about 1.44 to 1.5k tok/s), gpt-oss split-K rel-sink decode attention, Muse and Gemma 4 fusions ([PERFORMANCE_NOTES.md](PERFORMANCE_NOTES.md)).
- **Memory and tooling:** KV reserve hint with 4096-row growth steps; repeatable benchmark matrix (`scripts/bench_matrix.py`); GPU shader-archive cache lint in `make lint` ([developing.md](developing.md)).

## Shipped since 0.4.0 (on `main`)

- **Models & formats:** Liquid AI LFM2-8B-A1B (`lfm2moe` and dense `lfm2`, [FP_CONTRACT_LFM2.md](FP_CONTRACT_LFM2.md)); GGUF `NVFP4`, `Q1_0`, `Q2_0`, and `PTQ1_0` (Exact, Fast, and encoders; [QUANT_LAYOUT.md](QUANT_LAYOUT.md)); fail-closed refusal for `prism.hadamard.*` rotated GGUFs.
- **Serving ingress:** dual-lane blocking HTTP ingress (`serve/ingress.rs`) across single-model, router, and encoder servers — dedicated control lane (`/health`, `/metrics`, `/v1/models`, `/slots`, lifecycle), `total_slots + max_queue_depth` generation worker sizing with endpoint-native `429` + `Retry-After: 1`, blocking `accept()` with loopback-safe wakeup, and whole-request `408` read deadlines.
- **Fast-tier kernels & encoders:** register-resident Fast flash prefill for `D ∈ {64, 128, 256, 512}` (`flash_attn_t1.metal`, `flash_attn_wide_t1.metal`), including symmetric `AttnMask::BidirectionalWindow` tile-skipping on both sides routed for ModernBERT and EmbeddingGemma under `ExecMode::Fast`; gpt-oss Fast MoE decode bias + clamped `swiglu_oai` fusion; Inkling 2 decode (`t <= 4`) wired to split-K `t1_attn_rel_sink_decode`.
- **Correctness & hygiene:** fixed massive-activation catastrophic cancellation in T1 `Q4_K`, `Q5_K`, and `Q6_K` decode kernels (`~1.6e-5..3.2e-5` → `~2.1e-8..2.6e-8`); `EPT = D / 32` alignment gate and `simdgroup_f16_f32` cleanup in `fast_rel_sink.rs`; Q4_0 doc cleanup; `tests/tool_formats/` split and Nemotron string-arguments retry coverage.

## Open items within the shipped capabilities

Left (GGUF):
- T1 fused kernels for `IQ1_S`/`IQ1_M`/`TQ1_0`/`TQ2_0` (these run the exact T2 kernels under `ExecMode::Fast`); `IQ1`/`IQ2`/`IQ3`/`TQ` encoders; a `quantize` target for `NVFP4` (the blocks encode, the file would lack the `.scale` tensors); a 1-bit plane for `Q1_0` (stored as 2-bit codes, 2.125 bits per weight). Pre-tokenizers (`qwen2`/`qwen35`/`qwen4`, `llama3`/`llama4`, `inkling2`, `deepseek-r1-qwen`, `"llama"` & `"gemma4"` SPM-BPE, `"bert"`/`"wpm"` WordPiece) and `llama.cpp` PPL/KLD bounds ([EVAL.md](EVAL.md)) are done.
- Quantiser: the per-row encoder is still the scalar reference, 4–20x slower than `llama-quantize` (rows are already split over `--threads N`, byte-identical for any count); speeding it up is optional polish ([quantize-guide.md](quantize-guide.md)).

Long context (item 3) caveats and open issues:
- Window mode keeps the keys' original RoPE positions (StreamingLLM re-positioning not done); 4-bit KV runs but is an experiment, not a supported mode.
- Decode attention speed ([measurements](roadmap-history-capabilities.md#long-context-v1-kv-cache--q8-quality-log)). Q8 does not pay for itself in speed here.
- Window-mode multi-row memory grows with W x chunk; a smaller chunk bounds it.
- Compaction (defrag): not needed; capacity shrink planned in [COMPACTION.md](COMPACTION.md).
- Full-mode prefill attention at very long contexts is quadratic (existing prefill schedule).
- **Paged attention (plan E):** `rustmlx serve` runs batched multi-slot decode with CoW radix prefix
  reuse over contiguous per-slot caches; `kvcache::PagedKvPool` exists but serve does not use it yet.

Mixture of experts: router auxiliary load-balancing loss training is still out of scope.

Hybrid linear attention (Qwen3.5): open issues in [LINEAR_ATTENTION.md](LINEAR_ATTENTION.md), "Status and results". Rule: the
recurrence is the only schedule; a faster prefill needs a proof of identical bits (FP_CONTRACT_LINEAR_ATTENTION.md).

## What remains (prioritised)

### Next parallel wave (disjoint, ready to pick up)

- **Cross-encoder reranking (`/v1/rerank`)** on `BertModel` (`Tokenizer::encode_pair`, `cls.*` GGUF, classification head) — item 4 below.
- **HF → GGUF export for encoders** (`modules.json`, inverse encoder tensor maps, WordPiece/Unigram writers) — item 4 below.
- **MTP polish & batched DeepSeek2 / Glm5Next verify** (`--mtp-min-accept`, per-model avg-accept-length gauge in `/metrics`, `nn/batch_decode.rs`) — item 5 below.
- **Memory & mapped weights:** `KvCache::shrink_to_fit` / `shrink_to` ([COMPACTION.md](COMPACTION.md)) and/or lifting the 16 GiB view window + mappable `Q6_K` layout for Mistral Small 4 — Open items & item 8 below.

1. **Serving internals:** ragged `B > 1` batched decode (up to 16 slots per weight read) and dual-lane blocking HTTP ingress (`serve/ingress.rs`: dedicated control lane, `total_slots + max_queue_depth` sizing with `429` + `Retry-After`, blocking `accept()`, and whole-request `408` read deadline) already ship; what is left:
   - **Paged KV in serve (Plan E):** `kvcache::PagedKvPool` (refcounted 256-token blocks, CoW) exists as a library primitive, but serve slots still use one contiguous `KvCache` each plus the radix prefix cache, and no attention kernel reads through a block table.
   - **Multi-model router contention baseline:** move the out-of-repo multi-repeat benchmark (records commit / CPU / memory / macOS; 3 repeats per large-model `prefill_chunk` in `{256, 512, 1024, 2048}`; solo small-model decode, uncontended large-model 4k TTFT, every decode stall `> 50 ms` in order) into `scripts/` with no external Python deps; make it build or locate the binary for the checked-out commit and refuse a dirty tree (today it records the cwd's HEAD but runs a shared `target/release` binary); add an idle-machine check. Run it on main (encoders and DeepSeek2/GLM MTP are now on main) and record the baseline; it gates the next two items.
   - **Time-budgeted prefill chunks** in the router (after the baseline).
   - **The ~100 ms fixed cost per prefill chunk** under contention (after the baseline). Hypothesis: the global `PREFILL_SCRATCH` buffer (`alloc.rs`, documented as "dropped before resizing or decode") is dropped and re-allocated when another model decodes between chunks.
2. **Incremental single-sequence kernel polish (demand-driven):**
   - Long-context (`10k+`) MLA decode & prefill tuning (software-pipelined K double-buffering, `W_uk`/`W_uv` + FP16 `attn_q_b` dense-mm slice, `half4` SRAM staging in prefill attention if profiles justify it).
   - End-to-end `glm_moe_dsa` GGUF loader wiring once a real `GLM-5.3` / `GLM-5.3-Flash` GGUF checkpoint with `blk.N.indexer_*` / KDA / mHC tensors is published.
3. **Hardware FP baselines on M1, M2, and M5 (`Portability` below):**
   - `Apple M3 Ultra` and `Apple M4 Pro` baselines are committed (`0` mismatches). Collect and commit `scripts/fp-baseline.sh --tests` records on M1 (Apple7), M2 (Apple8), and M5 (Apple10); `GpuCaps::metal4_tensor` is plumbed for future M5 Metal-4 tensor ops.
4. **Encoder follow-ups.** The RoBERTa / ModernBERT / Jina-v2 / NeoBERT / EuroBERT / EmbeddingGemma / T5 encoders, the Unigram tokenizer, the `embed` CLI, the encoder `/v1/embeddings` server, and T1 Fast-tier `BidirectionalWindow` flash prefill (`D ∈ {64, 128, 256, 512}`, routed for ModernBERT and EmbeddingGemma under `ExecMode::Fast`) are on main; what is left:
   - **Cross-encoder reranking on `/v1/rerank`:** main's `/v1/rerank` serves decoder rerankers only (`Qwen3-Reranker` `yes`/`no` log-softmax with shared-prefix KV reuse; `query`, `documents`, `top_n`), and the BERT GGUF loader skips `cls.*` tensors. Add `Tokenizer::encode_pair` (`BertProcessing`, `RobertaProcessing`, `TemplateProcessing` pairs with `token_type_ids`) and a classification head on `BertModel`: BERT `pooler.dense → tanh → classifier` (e.g. `cross-encoder/ms-marco-MiniLM-L-6-v2`), RoBERTa/XLM-R `classifier.dense → tanh → classifier.out_proj` (e.g. `BAAI/bge-reranker-base`, `bge-reranker-v2-m3`), plus GGUF `cls.*`; serve it from the encoder server with the same request/response schema (one joint forward per query–document pair instead of `yes`/`no` logits).
   - **HF → GGUF export for encoders:** `hf_to_gguf` converts only decoder Llama / Qwen2 / Qwen3 (+MoE) / Qwen3.5 checkpoints with a byte-level BPE `tokenizer.json` (sentencepiece and non-BPE tokenizers are refused). Extend it (`hf_to_gguf/{tensors,tokenizer}.rs`) to sentence-transformers layouts (`modules.json`, `1_Pooling`, `2_Dense`/`3_Dense`), inverse tensor maps for `bert`, `roberta`, `nomic-bert`, `t5encoder` and `gemma-embedding` (norm weights written as `w + 1`: `GemmaEncoderModel` adds 1 when loading SafeTensors and nothing when loading GGUF), and WordPiece (`bert`) + Unigram (`t5`) GGUF tokenizer writers.
5. **MTP follow-ups (Qwen4 and DeepSeek2/GLM MTP are on main):**
   - **Real-checkpoint validation:** so far only synthetic GGUF tests (`0-ULP` `GPU == CPU`, MTP lossless vs no-MTP). On real DeepSeek-V3/R1 and `glm4_moe_lite` / `glm_moe_dsa` / `glm5next` GGUFs with `nextn_predict_layers > 0`: first-step MTP logits against the reference implementations, real acceptance rate, the best default draft depth, and tok/s against `--spec-ngram`.
   - **Batched (`B > 1`) MTP verify for DeepSeek2 / Glm5Next:** on main `nn/batch_decode.rs` excludes `deepseek2` and `glm5` models, so multi-slot batched MTP (`propose_draft_batch`) stays Qwen4-only; single-slot serve and `generate` cover them.
   - **Polish:** a CLI knob for the adaptive-backoff acceptance threshold (e.g. `--mtp-min-accept`; fixed constants today), tuned on top of the periodic re-probing backoff in `mtp/policy.rs`; a per-model average-accept-length gauge in `/metrics` (today only `n_draft_total` / `n_draft_accepted_total`, summed over MTP, draft model and n-gram).
   - **Gemma 4 MTP: gated, not planned now:** official Gemma 4 checkpoints ship no NextN weights; `--draft-model` and `--spec-ngram` already work on Gemma 4.
6. **Demand-driven extensions (parked):**
   - **More vision and other media:** image input ships for Qwen4, Gemma 4, Mistral Small 4 and Muse Glimmer 1.5 (`--mmproj`, [VISION.md](VISION.md)); parked: Qwen3/3.5-VL and Llama 4 projectors, animated WebP, video and audio input.
   - **Niche GGUF quants** (see also [Open items](#open-items-within-the-shipped-capabilities)): T1 kernels for `IQ1_*`/`TQ*`, `IQ1`/`IQ2`/`IQ3`/`TQ` encoders, an `NVFP4` quantize target, and a 1-bit `Q1_0` plane.
7. **Speed gaps found by the 0.4.0 matrix** (measured in [PERFORMANCE_MATRIX.md](PERFORMANCE_MATRIX.md) and [QUANT_MATRIX.md](QUANT_MATRIX.md); priority order):
   - **High: prefill is 0.68 to 0.80 of llama.cpp on every quant type** (gpt-oss 0.77), the largest and most uniform gap. Register-resident Fast flash prefill kernels for `D ∈ {64, 128, 256, 512}` are now on main, leaving `t1_gguf_mm` GEMM (~15 TFLOP/s, ~80% of prefill time; five tiling/pipelining experiments did not close it, see [PERFORMANCE_NOTES.md](PERFORMANCE_NOTES.md)). Why first: it affects every model.
   - **Medium: Q5_0 decode 0.86 / 0.72 (64 / 8k tokens):** generic planar kernel, no interleaved layout; no supported model file uses Q5_0, so only if one appears.
   - **Medium: rel-sink decode attention at depth:** one simdgroup per key, 2.2 ms per token at 8k against about 0.3 ms of K/V bytes; a two-key-per-lane or tiled variant (gpt-oss MoE decode bias + `swiglu_oai` fusion and Inkling 2 decode wiring onto `t1_attn_rel_sink_decode` are now on main).
   - **Medium: Gemma 4 prefill (0.72 to 0.75) and the head-group attention kernel:** dense Q4_0 and MoE bucket matmuls plus D=512 / SWA flash prefill; depends on the prefill GEMM work above.
   - **Low, conditional: Exact-tier MLA split-K,** only if the matrix shows an occupancy-bound long-context MLA model (Mistral Small 4 is not yet measured): define the split tree in `reference` and regenerate the golden hashes.
   - **Low, only after the matrix: indirect command buffers and a quantised latent cache** (`--kv-quant` is refused for MLA; the MLA kernel is not bandwidth-limited yet).
8. **Models not done:**
   - **Mistral Small 4 clean run on a 96 GB machine** (high, blocks its benchmark row): needs the 16 GiB view window lifted and a mappable Q6_K layout; only 25.7 of 72.6 GB stays mapped today.
   - **Laguna-S-2.1 (117.6B)** (medium): needs an exclusive machine to validate.
   - **NemoChonk / Mistral NemoChonk** (low): re-check stability before claiming support.
   - **LFM2 follow-ups** (low): a Pythonic tool-call family (`<|tool_call_start|>[f(a=1)]<|tool_call_end|>`; calls come back as content today), Fast-tier decode fusions (decode is 0.75 to 0.80 of the reference), a real dense `lfm2` run, LFM3 and the sliding-window and decision-head variants (refused).
9. **Formats and media not done:** audio and video input and animated WebP (low, parked with the vision work in item 6).
10. **Speculative decoding and memory:** EAGLE / DFlash drafters and locally trained drafters (low); MoE expert streaming from NVMe for models above RAM (low, large design); paged KV in `serve` stays under item 1.
11. **Test and hygiene backlog (small, do alongside related work):**
   - Remove remaining unnecessary `simdgroup_f16_f32` gates on other decode kernels that only use `simd_sum` (done for `fast_rel_sink.rs` alongside its D=256 `EPT = D / 32` alignment gate; K-quant huge-activation cancellation fixes/tests, Q4_0 doc cleanup, `tests/tool_formats/` split, and Nemotron string-arguments retry tests are done).
   - Nemotron real-template local check never run (24.6 GB GGUF; the shipped template is clean-room).
   - Qwen3-style idioms in the Nanbeige and MiniCPM5 synthetic templates (a possible Apache notice); Gemma 4 KV-reserve before / after not measured; radix prefix export is not trimmed.

Not planned (by decision): standalone GQA `glm4moe` MTP; GLM MTP targets `glm4_moe_lite`, `glm_moe_dsa` and `glm5next` only.

## Portability: M1 to M5
Every measured FP fact (flush-to-zero with tininess before rounding, correctly rounded
`sqrt`/`rsqrt`, the conversion behaviour) is a property of the hardware, established and verified
with zero mismatches on **Apple M3 Ultra** (`macOS 27.2.1`) and **Apple M4 Pro** (`macOS 27.0.1`,
`docs/fp-baselines/Apple-M4-Pro__macos-27.0.1-26A434.txt`). Claim support only for chips that have
a committed baseline.
- Run `fpcheck --full` (or `scripts/fp-baseline.sh [--tests]`) on one machine per remaining family:
  M1/M2 (Apple7/8) and M5 (Apple10). Commit the `docs/fp-baselines/*.txt` it writes.
- If a chip diverges, `reference::ops` stays the single source of truth and that chip's
  kernels emulate it, as the before-rounding flush already is. The contract is never forked
  per chip.
- **Dual-mode execution (shipped):** T1 kernels live in isolated `crates/kernels/src/msl/fast/` domains
  (enforced by `t1_t2_msl_isolation`); coverage and speedups in [roadmap-history.md](roadmap-history.md#dual-mode-execution-t1-fast-vs-t2-exact).
- **Kernels (T2 exact path):** plain MSL, safe math, `contract(off)`, register-resident schedules,
  no `simdgroup_matrix`, Metal 4 or TensorOps. Pipelines verify SIMD width 32 and at least 256 threads
  (128 for isolated T1 fast domains) at creation, and refuse otherwise.
- Family detection (`supportsFamily`) only if a measurably faster variant appears for a
  family. It may change scheduling constants, never arithmetic order. Metal 4 / TensorOps,
  if ever, is a separately contracted path.
- GitHub's macOS arm64 runners are VMs without Metal access, so CI cannot collect baselines.

## Later / optional: parallelism

None of this needs async runtimes (no Tokio) or external crates.

- **CPU reference speed for large models:** parallelise across the output rows of matmul
  and attention, keeping each row's operation order fixed. A tiny hand-rolled thread pool,
  or `std::thread::scope`, is enough. This does not affect the T2 contract.
- **Host-side overlap (very late):** double-buffering or multiple command queues, so the
  CPU prepares the next batch while the GPU runs.
- **Python/C bindings (done in `crates/capi`; [capi.md](capi.md)):** synchronous C11 ABI and
  zero-dep Python `ctypes` bindings are shipped; async wrappers, if wanted, sit outside the core library.

## Much later: multi-machine tensor parallelism

Start only once there is a concrete multi-machine target (an M3 Ultra's two dies appear as one `MTLDevice`, so multi-device means several Macs over Thunderbolt or Ethernet via `std::net`, zero dependencies):

- **Sharded weights:** column- and row-parallel linear layers and per-head attention shards, loaded zero-copy per rank.
- **Local compute stays T2:** each rank's matmul and attention are the existing single-device kernels, unchanged.
- **Deterministic all-reduce:** a primitive whose reduction order (fixed binary tree in rank order) is specified in `reference`, independent of packet arrival order.
- **Same model:** lazy graph plus explicit `eval`; communication is a graph node, not hidden global state.
