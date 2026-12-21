# Changelog

All notable changes to rustmlx. Format: [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). The
project is pre-1.0: a minor version may change flags and the Rust API (the C ABI only grows).

## [Unreleased]

### Added (models)

- Liquid AI LFM2-8B-A1B (`lfm2moe`; the dense `lfm2` layout too): gated short-convolution and q/k-normed RoPE attention
  layers with dense and sigmoid-routed MoE feed-forwards, the `lfm2` pre-tokenizer, GGUF only
  ([contract](docs/FP_CONTRACT_LFM2.md)). It runs on the Nemotron-H block machinery (two blocks per layer), so it
  shares its cache, prefix reuse and refusals (no LoRA, steering, speculative decoding or context shift). The chat
  template in the repository is a clean-room stand-in (the real one is under the LFM Open License). LFM2's Pythonic
  tool calls are not parsed yet: they come back as content.

### Added

- Dual-lane blocking HTTP ingress across single-model, multi-model router, and bidirectional encoder servers (`serve/ingress.rs`): a dedicated control lane keeps `/health`, `/metrics`, `/v1/models`, `/slots`, and router lifecycle endpoints responsive behind saturated SSE streams; generation workers size to `total_slots + max_queue_depth` (lifting the 32-worker cap) with endpoint-native `429 Too Many Requests` + `Retry-After: 1` backpressure; blocking `listener.accept()` with loopback-safe shutdown wakeup replaces the 5 ms poll; whole-request `408 Request Timeout` read deadlines guard headers and body.
- T1 Fast-tier flash prefill support for symmetric `AttnMask::BidirectionalWindow` (`|i - j| <= half_window`, tile-skipping on both sides) across `D ∈ {64, 128, 256, 512}` (`flash_attn_t1.metal`, `flash_attn_wide_t1.metal`), with `ExecMode::Fast` encoder attention routed to it for ModernBERT and EmbeddingGemma (`ExecMode::Exact` stays on the T2 0-ULP path).
- GGUF quant types `NVFP4` (ggml type 40: UE4M3 scale per 16 weights, E2M1 nibbles; the file's F32 `<name>.scale` tensor
  is folded into the planes at load, `.input_scale` is not needed without activation quantisation), `Q1_0` (41),
  `Q2_0` (42) and `PTQ1_0` (143, ternary, group 128): CPU reference, exact GPU kernels (0 ULP against it and against
  ggml 1.3.0's `dequantize_row_*` hashes), `ExecMode::Fast` fused GEMM, decode matvec and MoE kernels, and encoders
  that match ggml's `quantize_*` byte for byte (`rustmlx quantize --tensor-type` takes `Q1_0`, `Q2_0` and `PTQ1_0`;
  `NVFP4` is refused there because a written file would lack the `.scale` tensors). `Q1_0` is stored as 2-bit codes in
  memory. See [QUANT_LAYOUT.md](docs/QUANT_LAYOUT.md).

### Changed

- Fast-tier gpt-oss MoE decode fuses `gate`/`up` expert biases + clamped `swiglu_oai` (`aux == 2`) and `down` expert bias (`aux == 1`) into `t1_moe_gguf_[bucket_]qmv[_act]` (Exact tier untouched); Inkling 2 decode (`t <= 4`) now routes onto split-K `t1_attn_rel_sink_decode` under `ExecMode::Fast`.
- A GGUF file with `prism.hadamard.*` metadata (PrismML's Hadamard-folded weights, whose matmul inputs are rotated) is refused
  at load with `Error::Unsupported`; it used to load as a different, broken model.

### Fixed

- Fixed catastrophic cancellation on massive activations over zero weights in the T1 interleaved `Q4_K`, `Q5_K`, and `Q6_K` decode kernels (`gguf_q4k_t1.metal`, `gguf_q5k_t1.metal`, `gguf_q6k_t1.metal`), reducing max relative error from `1.6e-5..3.2e-5` to `~2.1e-8..2.6e-8` (T2 untouched).
- Fixed `fast_rel_sink.rs` decode vector-load alignment gate to check `EPT = D / 32` (`2/4/8`-element alignment for `D = 64/128/256`) and row-major `q`/`rt`, and dropped its unnecessary `simdgroup_f16_f32` gate on the `simd_sum`-only decode path.

## [0.4.0] - 2026-12-20

The first release since v0.3.1: new model families, vision input, tool-call parity with llama-server, quant
layouts and a benchmark matrix against llama.cpp.

### Added (models)

- Kimi-Linear (`kimi_linear`): MLA plus KDA linear-attention decoder with a sigmoid-gated MoE, the `kimi-k2`
  pre-tokenizer and the Kimi tool family; GGUF only. The chat template text is Moonshot's MIT-licensed one, kept with
  its notice in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
- NVIDIA Nemotron-H (`nemotron_h` / `nemotron_h_moe`: Nemotron-3 Nano 30B-A3B): Mamba2 scan kernel, hybrid
  Mamba2 / NoPE-attention / squared-ReLU MoE decoder, GGUF only ([contract](docs/FP_CONTRACT_NEMOTRON_H.md)).
- Nanbeige4.3-3B (`nanbeige`): a Llama decoder whose 22 blocks run twice with shared weights (44 KV slots, the
  final norm between loops), GGUF only ([contract](docs/FP_CONTRACT_NANBEIGE.md)). The SentencePiece tokenizer now
  honours `tokenizer.ggml.metaspace.prepend_scheme = first` (no dummy `▁` after a special token).
- MiniCPM5-15B-A2.5B (`minicpm5_moe`): gated-attention MoE decoder (sigmoid routing, shared expert, dense first block),
  the `minicpm5` pre-tokenizer and the `<function name=..><param name=..>` tool family ([contract](docs/FP_CONTRACT_MINICPM5.md)).

### Changed

- Decode and prefill speed (Fast tier, Exact unchanged): Qwen4 prefill about 1,440 to 1,500 tok/s (split-K narrow GEMMs,
  4-column GatedDeltaNet scan), Muse norm-pair and attention-gate fusions, Gemma 4 norm-pair fusion, GLM-4.7-Flash
  decode +15 to 29% from one-row dense matvec kernels. Measured against llama.cpp in
  [PERFORMANCE_MATRIX.md](docs/PERFORMANCE_MATRIX.md) and [QUANT_MATRIX.md](docs/QUANT_MATRIX.md); prefill is still 0.68 to 0.80 of llama.cpp.
- Mapped weights: Q4_K tensors stay zero-copy mapped from the GGUF file ([MAPPED_WEIGHTS.md](docs/MAPPED_WEIGHTS.md)).
- KV cache grows in 4096-row steps with a per-request reserve hint (`serve` bounds it by the context size), which
  removes the first-long-prompt growth stall.
- MLA decode attention (GLM-4.7-Flash, DeepSeek, Mistral Small 4) runs a `simdgroup_matrix` kernel in Fast mode
  (`tq == 1`, f16 latent, or bf16 on Apple9+, `dk` and `dv` multiples of 64): GLM-4.7-Flash about 52 -> 56 tok/s at 8k and 27 -> 36 at 32k
  of context (from 4096 visible keys; shorter contexts keep the scalar kernel). Its bits differ from the previous Fast kernel; Exact is unchanged. `RUSTMLX_MLA_SCALAR=1` restores the old kernel.
- A reasoning thought (`<think>` / `[THINK]`) no longer ends with the whitespace before its close tag or the
  call that ended it, and an answer that begins with a Qwen-XML tool call has no blank `content`.

### Breaking changes

- Rust API: `hf_to_gguf::ConvertOptions` gained the field `on_tensor: Option<TensorHook>`. Code that builds the
  struct literally must add `on_tensor: None` (or use `ConvertOptions::new`).
- `rustmlx quantize` now writes the output beside its destination and renames it into place; it refuses a
  directory, an input file, a missing directory or an unwritable target before reading any model. A run that
  used to overwrite a file in place now fails fast.
- Flag combinations that were silently ignored are now refused (`generate`, `serve`; router modes refuse
  single-model flags). Scripts that passed ineffective flags see an error instead of a quiet no-op.
- `serve` refuses `--lora` where it is not applied, and
  trainers refuse architectures that have no adapters at construction rather than later.
- Quantised output is re-pinned to the 1.2.0 reference (GGUF encoders compute in plain IEEE `f32`; 4-dim tensor
  infos are written like the reference): files re-quantised with 0.4.0 can differ byte for byte from ones written by 0.3.1.
- No CLI flag was removed or renamed since v0.3.1 (checked by diffing every subcommand's `--help`); the C ABI
  header only gained symbols (sampler chain, LoRA adapters, `ExecMode`).

### Added

- **Vision input (`--mmproj`)** for Qwen4, Gemma 4, Mistral Small 4 (`pixtral`) and Muse Glimmer 1.5, in `serve`
  (OpenAI `image_url`, Anthropic `image`, Ollama `images`, Responses `input_image`; up to 16 images, 256 MiB media
  budget, never persisted) and `generate --image`; per-model `mmproj` in the router (`-m ALIAS=PATH,mmproj=PATH`
  or the `mmproj` key of `--models-config`); `--image-min-tokens` / `--image-max-tokens`. Zero-crate JPEG
  (baseline + progressive), PNG, GIF, BMP and WebP (lossy + lossless) decoders ([VISION.md](docs/VISION.md)).
- **Models:** Mistral Small 4 119B-A6B (`mistral4`, with HF to GGUF conversion), Muse Glimmer 1.5 (1M context,
  `reasoning_effort` levels), gpt-oss (`gpt-oss` GGUF, MXFP4, Harmony template; 20B and 120B files checked against llama.cpp, [EVAL.md](docs/EVAL.md)), Llama 3.1
  `rope_freqs` GGUFs, Mistral / Mixtral / Phi-3 sliding windows, GLM-5 Next and Mistral 3 (YaRN + Tekken), the
  encoder family (RoBERTa, ModernBERT, Jina v2, NeoBERT, EuroBERT, EmbeddingGemma, T5; `rustmlx embed`,
  `/v1/embeddings`), MTP drafting for DeepSeek2 / GLM / GLM-5.
- **Tool calling parity with llama-server:** Gemma 4, DeepSeek, GLM, Mistral (Nemo / v0.3 lists with call ids,
  Ministral 3 / Devstral / Small 3.2 / 4), Muse Glimmer ATEM and Inkling 2 formats, `parallel_tool_calls`,
  `tool_choice` `auto` armed on the same triggers as llama-server (token-checked), `[THINK]` reasoning channel,
  llama-server-compatible `finish_reason` and usage chunk ([SERVE_TOOLS_PARITY.md](docs/SERVE_TOOLS_PARITY.md)).
- **Serving:** multi-model router (`-m ALIAS=PATH`, `--models-config`, `--memory-budget`, lifecycle, weighted
  scheduling, telemetry; [SERVE_ROUTER.md](docs/SERVE_ROUTER.md)); OpenAI Responses API; logprobs, `logit_bias`,
  `/tokenize`, `/detokenize`, `/apply-template`, `--metrics`; draft-model and batched n-gram speculative decoding;
  slot save / restore, `--cache-disk`, `--context-shift`; runtime multi-adapter LoRA (`--lora`, `--lora-scaled`,
  `/lora-adapters`) and control vectors; `--slots auto`, `--profile`, `--coop-prefill-chunk`, continuous piggyback
  prefill + decode; the router reports ready only after its preloaded models attach.
- **Quantisation:** streaming HF safetensors to GGUF to quantised output in one pass (no intermediate file),
  `q4_1`, `q4_k_s`, `q3_k_l`, `mxfp4_moe`, `--tensor-type[-file]`, `--leave-output-tensor`, `--output-tensor-type`,
  `--token-embedding-type`; loading `MXFP4`, `IQ1_S`, `IQ1_M`, `TQ1_0`, `TQ2_0`; Gemma 4 `imatrix`.
- **Steering and abliteration:** the `rustmlx abliterate` subcommand (probe, steer, lora, excise, verify; five
  direction estimators, MoE expert-granular surgery, KL-constrained auto-select) and steering on gpt-oss and
  DeepSeek2 ([CLI_STEER.md](docs/CLI_STEER.md)).
- **LoRA:** GGUF LoRA adapters name their modules in `target_modules`, shared-expert tensors load from GGUF
  adapters, mixed ranks survive `save_peft`; native batched decode with an active adapter.
- **C ABI / Python:** sampled generation, LoRA adapters and `ExecMode` in `librustmlx_capi` and the `ctypes`
  package; stale-KV and poisoned-model recovery checks.
- **Speed (Fast tier):** split-K and vectorised T1 kernels for GGUF / MoE GEMM, flash attention up to head dim 512,
  T1 split-K decode attention at any key count, batched MTP and GatedDeltaNet rollback, 2.8x faster load of a 109B
  model (inline repack on a parallel pool), non-absorbed MLA prefill.
- **Q4_K, Q5_K and Q6_K interleaved row layout** (in memory only, GGUF files unchanged): one array per row and new
  decode matvec kernels; Muse Glimmer 1.5 decode at 64 tokens of context 26.4 to 28.6 tok/s from Q4_K alone; the decode
  matvec reads 47 to 75% more bytes per second for Q5_K and 12 to 32% for Q6_K ([QUANT_LAYOUT.md](docs/QUANT_LAYOUT.md)).
- **Q4_0 pair-interleaved row layout** (in memory only): 9 words per two 32-element blocks, no extra bytes, and new
  decode matvec kernels (+13 to +27% GB/s on the Muse 1.5 shapes, [QUANT_LAYOUT.md](docs/QUANT_LAYOUT.md)); **gpt-oss
  decode attention** runs a split-K Fast kernel instead of the three-stage exact one (8k-context decode 63 to 100 tok/s on the 20B).
- **Tooling:** `make lint` prunes the macOS GPU shader archive cache (`RUSTMLX_GPU_CACHE_*`, [developing.md](docs/developing.md)).

### Changed

- rustmlx tracks the latest stable Rust (tested on 1.100.1; run `rustup update` first). The manifest keeps a feature-driven floor,
  `rust-version = "1.88"` (let-chains; the workspace builds, tests and examples included, on 1.88.0), inherited by every crate. Three atomic `try_update` calls became one
  compare-exchange helper, so the code does not depend on Rust 1.95; new Clippy range-loop lints from 1.100 were fixed
  and the redundant `homepage` manifest key was dropped.
- The GitHub Actions workflow was removed (it kept failing; hosted macOS runners have no Metal access); `make check` is the gate.
- `--low-mem` also picks flash attention up to head dim 512.
- Memory accounting separates mapped weight files from owned buffers (`alloc::owned_bytes`, `mapped_bytes`);
  quantised tensors release their file pages after the repack.
- The C ABI `rx_version` reports the crate version; `GET /api/version` keeps its fixed Ollama-compatible `version` and
  gains `rustmlx_version` with the crate version.
- Docs reconciled with the code: the serve reference moved to SERVE_REFERENCE.md, the quantize reference to
  CLI_QUANTIZE.md, the AMD 8-K comparison to EVAL.md and the serving benchmarks to SERVE_TUNING.md.

### Fixed

- Quantize partial-file handling (unique partial per run, no locks, Ctrl-C cleanup, inode checks before rename).
- Many `serve` issues found in review: draft-model failures cost a step instead of the request, router
  scheduling and lifecycle (13 findings), a dormant lazy grammar no longer changes the decode path, Anthropic
  non-streaming `stop_reason`, Qwen XML parallel calls, context shift on every endpoint.
- GGUF: real tensor dims kept (padding stripped only in 4-dim 1.2.0 files), Qwen ignores `attention.sliding_window`,
  `HostMem::zeroed` page alignment, MLA `weight_bytes` count.
- Grammar masks no longer fail on run-chain look-ahead errors; top-k sampling no longer sorts the vocabulary.
- Mistral Small 4: MoE down projection on the f32 schedule, Llama-4 query temperature, YaRN log multiplier.
- WebP: group-count DoS, shared header check, lenient RIFF size.

### Known issues

- `encoder_server_bounds_connections` is timing-sensitive under heavy machine load; rerun once if it alone fails.
- `moe_expert_lora_training_dropout_peft_and_gguf_bit_exact` failed once (GPU != CPU) under heavy load and passed
  on rerun; under investigation.
- Speed: decode still trails llama.cpp on Q4_K models; numbers and the remaining gap are in
  [PERFORMANCE.md](docs/PERFORMANCE.md).
- Mistral Small 4 (72.6 GB Q4_K_M) loads and passes its checks, but only 25.7 GB of it stays mapped (16 GiB per view),
  so a clean decode benchmark on a 96 GB machine is not recorded.
- The Nemotron template is a clean-room synthetic one
  (NVIDIA's license is not permissive), so its real-template check is not part of this release.
- Not on this release: video or audio input, animated WebP, `NVFP4`, `Q1_0`/`Q2_0`, EAGLE / DFlash drafters, MoE expert
  streaming from disk, paged KV in `serve` ([ROADMAP.md](docs/ROADMAP.md)).

### Verification

Real-model checks recorded in the repository (M3 Ultra, macOS 27): Muse Glimmer 1.5 against llama.cpp on the same
GGUF, 3,060 scored tokens: PPL 6.1883 vs 6.1885, mean KLD 1e-6, top-1 equal on 100 % of positions, chat template
byte-equal to jinja2 ([FP_CONTRACT_MUSE_GLIMMER.md](docs/FP_CONTRACT_MUSE_GLIMMER.md)). Vision: first-token KL
against the reference 0.0000 to 0.0002 on Gemma 4 26B and 0.017 on Qwen4-35B for a photo, projector row parity per
image in [VISION.md](docs/VISION.md). Mistral Small 4: embedded chat template pinned to jinja2 goldens, `pixtral`
tower checked against transformers on a random tower, tokenizer checked on the real vocabulary. Smoke run for this
release on Qwen3-8B Q4_K_M and Qwen3.5-0.8B: `generate`, `serve` (chat, streaming, tools, embeddings, OpenAI Python
client), `imatrix`, `quantize`, `lora-train` and `generate --adapter` all pass from a fresh clone. `make check`
passed three times in a row. Platform: tested on macOS 27 / M3 Ultra only (macOS 15+ expected, Metal Shading Language 3.2 required); `make check` also passes on Rust 1.100.1; the workspace builds with 1.88.0 and 1.99.1.

[0.4.0]: https://github.com/kylebamboo/rustmlx/compare/v0.3.1...v0.4.0
