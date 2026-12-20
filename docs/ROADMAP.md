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
| The four capabilities (quant compatibility, training, long context & serving, speed `≤ 1.27x` llama.cpp) | done | [table and order](roadmap-history.md#from-exact-runtime-to-practical-alternative) |
| 1. GGUF: 25 types, multi-shard, tokenizers, native quantiser + `imatrix` | done; gaps [below](#open-items-within-the-shipped-capabilities) | [GGUF](roadmap-history-capabilities.md#gguf-item-1-file-config-tokenizer-quantised-types-quantiser) |
| 2. LoRA / QLoRA / DoRA / IA³ / DPO / full fine-tune | done | [LoRA / QLoRA](roadmap-history-capabilities.md#lora--qlora-item-2) |
| 3. Long context: KV modes, window + sinks, chunked prefill | done; open issues [below](#open-items-within-the-shipped-capabilities) | [Long context](roadmap-history-capabilities.md#long-context-item-3), [q8 log](roadmap-history-capabilities.md#long-context-v1-kv-cache--q8-quality-log) |
| Mixture of experts v1 (+ expert LoRA) | done | [MoE v1](roadmap-history-capabilities.md#mixture-of-experts-v1-frozen-experts-done), [moe.md](moe.md) |
| Waves 2–6: IQ3, Mixtral/Phi-4, BERT, C/Python ABI; Qwen4, Gemma 4, Inkling 2, Llama 4; serve; MLA; speculative decoding; router | done | [Wave 2](roadmap-history.md#wave-2-iq3-quants-mixtral--phi-4-bert--wordpiece-and-c11--python-bindings-done), [3–4](roadmap-history.md#wave-34-new-architectures-steering-multi-slot-http-serving--14x-kernel-sprint-done), [5](roadmap-history.md#wave-5-t1-qmv-split-native-mla-deepseek2--glm-47-flash--glm-53-speculative-decoding--shader-lint-done), [6](roadmap-history.md#wave-6-serving-parity-niche-gguf-quants--multi-model-router-done), [MLA](roadmap-history.md#native-mla-multi-head-latent-attention--done) |
| Dual-mode execution (T1 `ExecMode::Fast` / T2 `--exact`) | shipped | [Dual-mode](roadmap-history.md#dual-mode-execution-t1-fast-vs-t2-exact) |
| Hybrid linear attention (Qwen3.5) v1 | done; open issues in [LINEAR_ATTENTION.md](LINEAR_ATTENTION.md) | [Hybrid](roadmap-history.md#hybrid-linear-attention-qwen35-v1-done) |
| Benchmark logs, T2-safe kernel rounds | — | [PERFORMANCE.md](PERFORMANCE.md) |

## Open items within the shipped capabilities

Left (GGUF):
- `NVFP4` (fails closed with `Error::Unsupported`); T1 fused kernels for `IQ1_S`/`IQ1_M`/`TQ1_0`/`TQ2_0` (these run the exact T2 kernels under `ExecMode::Fast`); `IQ1`/`IQ2`/`IQ3`/`TQ` encoders. Pre-tokenizers (`qwen2`/`qwen35`/`qwen4`, `llama3`/`llama4`, `inkling2`, `deepseek-r1-qwen`, `"llama"` & `"gemma4"` SPM-BPE, `"bert"`/`"wpm"` WordPiece) and `llama.cpp` PPL/KLD bounds ([EVAL.md](EVAL.md)) are done.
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

1. **Serving internals:** ragged `B > 1` batched decode (up to 16 slots per weight read) already ships; what is left:
   - **Paged KV in serve (Plan E):** `kvcache::PagedKvPool` (refcounted 256-token blocks, CoW) exists as a library primitive, but serve slots still use one contiguous `KvCache` each plus the radix prefix cache, and no attention kernel reads through a block table.
   - **HTTP ingress lanes and sizing** (keep blocking workers; no async runtime): each connection holds one of 8–32 workers for its whole SSE stream, so `/health`, `/metrics` and cancels queue behind streams; the router's `min(4 × slots, 32)` cap leaves slots unused past 32 and hides waiting requests from its scheduler and 429s. Plan: a small lane for cheap endpoints; generation workers = total slots + per-model queue limits, `429` + `Retry-After` beyond; a short connection queue; blocking `accept` instead of the 5 ms poll; a whole-request read deadline.
   - **Multi-model router contention baseline:** move the out-of-repo multi-repeat benchmark (records commit / CPU / memory / macOS; 3 repeats per large-model `prefill_chunk` in `{256, 512, 1024, 2048}`; solo small-model decode, uncontended large-model 4k TTFT, every decode stall `> 50 ms` in order) into `scripts/` with no external Python deps; make it build or locate the binary for the checked-out commit and refuse a dirty tree (today it records the cwd's HEAD but runs a shared `target/release` binary); add an idle-machine check. Run it on main once the encoder and MTP merges land and record the baseline; it gates the next two items.
   - **Time-budgeted prefill chunks** in the router (after the baseline).
   - **The ~100 ms fixed cost per prefill chunk** under contention (after the baseline). Hypothesis: the global `PREFILL_SCRATCH` buffer (`alloc.rs`, documented as "dropped before resizing or decode") is dropped and re-allocated when another model decodes between chunks.
2. **Incremental single-sequence kernel polish (demand-driven):**
   - Long-context (`10k+`) MLA decode & prefill tuning (software-pipelined K double-buffering, `W_uk`/`W_uv` + FP16 `attn_q_b` dense-mm slice, `half4` SRAM staging in prefill attention if profiles justify it).
   - End-to-end `glm_moe_dsa` GGUF loader wiring once a real `GLM-5.3` / `GLM-5.3-Flash` GGUF checkpoint with `blk.N.indexer_*` / KDA / mHC tensors is published.
3. **Hardware FP baselines on M1, M2, and M5 (`Portability` below):**
   - `Apple M3 Ultra` and `Apple M4 Pro` baselines are committed (`0` mismatches). Collect and commit `scripts/fp-baseline.sh --tests` records on M1 (Apple7), M2 (Apple8), and M5 (Apple10); `GpuCaps::metal4_tensor` is plumbed for future M5 Metal-4 tensor ops.
4. **Encoder follow-ups.** The RoBERTa / ModernBERT / Jina-v2 / NeoBERT / EuroBERT / EmbeddingGemma / T5 encoders, the Unigram tokenizer, the `embed` CLI and the encoder `/v1/embeddings` server are on main; these build on them:
   - **T1 flash attention for bidirectional and symmetric-window encoders:** on main, `msl/fast/flash_attn_t1.metal` (`D ∈ {64, 128}`; `{256, 512}` in `t1_attn_flash_prefill_wide`) already attends to every key when `P.causal == 0`, but applies `P.window` only together with the causal flag, and `AttnMask` has only `None` and `Causal { offset, window }`. Add a symmetric bidirectional-window mode (`|i − j| < w`) that skips key tiles on both sides, and route `ExecMode::Fast` encoder attention (`eval/fast_attn.rs`, `bert.rs`, `gemma_embed.rs`) to it, so ModernBERT (`D = 64`, long context) and EmbeddingGemma (`D = 256`, 5:1 SWA) avoid `O(T²)` score scratch. The T2 exact path stays the reference (`GPU == CPU` 0-ULP). Prerequisite: on the encoder branch the GPU flash kernels treat any non-zero mask mode as causal (a review finding being fixed there).
   - **Cross-encoder reranking on `/v1/rerank`:** main's `/v1/rerank` serves decoder rerankers only (`Qwen3-Reranker` `yes`/`no` log-softmax with shared-prefix KV reuse; `query`, `documents`, `top_n`), and the BERT GGUF loader skips `cls.*` tensors. Add `Tokenizer::encode_pair` (`BertProcessing`, `RobertaProcessing`, `TemplateProcessing` pairs with `token_type_ids`) and a classification head on `BertModel`: BERT `pooler.dense → tanh → classifier` (e.g. `cross-encoder/ms-marco-MiniLM-L-6-v2`), RoBERTa/XLM-R `classifier.dense → tanh → classifier.out_proj` (e.g. `BAAI/bge-reranker-base`, `bge-reranker-v2-m3`), plus GGUF `cls.*`; serve it from the encoder server with the same request/response schema (one joint forward per query–document pair instead of `yes`/`no` logits).
   - **HF → GGUF export for encoders:** `hf_to_gguf` converts only decoder Llama / Qwen2 / Qwen3 (+MoE) / Qwen3.5 checkpoints with a byte-level BPE `tokenizer.json` (sentencepiece and non-BPE tokenizers are refused). Extend it (`hf_to_gguf/{tensors,tokenizer}.rs`) to sentence-transformers layouts (`modules.json`, `1_Pooling`, `2_Dense`/`3_Dense`), inverse tensor maps for `bert`, `roberta`, `nomic-bert`, `t5encoder` and `gemma-embedding` (norm weights written as `w + 1`: the encoder branch's `GemmaEncoderModel` adds 1 when loading SafeTensors and nothing when loading GGUF), and WordPiece (`bert`) + Unigram (`t5`) GGUF tokenizer writers.
5. **MTP follow-ups (after DeepSeek2/GLM MTP support lands; Qwen4 MTP is on main):**
   - **Real-checkpoint validation:** so far only synthetic GGUF tests (`0-ULP` `GPU == CPU`, MTP lossless vs no-MTP). On real DeepSeek-V3/R1 and `glm4_moe_lite` / `glm_moe_dsa` / `glm5next` GGUFs with `nextn_predict_layers > 0`: first-step MTP logits against the reference implementations, real acceptance rate, the best default draft depth, and tok/s against `--spec-ngram`.
   - **Batched (`B > 1`) MTP verify for DeepSeek2 / Glm5Next:** on main `nn/batch_decode.rs` excludes `deepseek2` and `glm5` models, so multi-slot batched MTP (`propose_draft_batch`) stays Qwen4-only; single-slot serve and `generate` cover them.
   - **Polish:** a CLI knob for the adaptive-backoff acceptance threshold (e.g. `--mtp-min-accept`; fixed constants today), tuned on top of the backoff rework on the MTP branch (today it can switch MTP off for the rest of a request); a per-model average-accept-length gauge in `/metrics` (today only `n_draft_total` / `n_draft_accepted_total`, summed over MTP, draft model and n-gram).
   - **Gemma 4 MTP: gated, not planned now:** official Gemma 4 checkpoints ship no NextN weights; `--draft-model` and `--spec-ngram` already work on Gemma 4.
6. **Demand-driven extensions (parked):**
   - **More vision and other media:** image input ships for Qwen4, Gemma 4, Mistral Small 4 and Muse Glimmer 1.5 (`--mmproj`, [VISION.md](VISION.md)); parked: Qwen3/3.5-VL and Llama 4 projectors, animated WebP, video and audio input.
   - **Niche GGUF quants:** an `NVFP4` decoder, T1 kernels for `IQ1_*`/`TQ*`, and `IQ1`/`IQ2`/`IQ3`/`TQ` encoders.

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
