# rustmlx

A pure-Rust, zero-dependency ML runtime for Apple silicon (Metal) with a **bit-exact** contract:
every GPU kernel equals a pure-Rust CPU reference bit for bit across inference, calibration, and
training. Loads Llama (incl. Llama 4), Mistral, Mixtral, Phi-4, DeepSeek (V2/V3/R1 MLA & R1-Distill),
Kimi K2, Kimi-Linear (KDA + NoPE MLA), GLM-4.7-Flash / GLM-5.3 (MLA/KDA/mHC/DSA), Qwen (dense, hybrid linear-attention, sparse MoE,
Qwen4), Gemma 4, Muse-Glimmer, Inkling 2, and BERT / `nomic-bert` encoders from HF / MLX safetensors
or single/multi-shard GGUF files; runs
128k+ inference and Matryoshka embeddings; trains **LoRA, QLoRA, LoRA+, DoRA, QDoRA, IA³,
DPO / SimPO / ORPO preference adapters, and full-parameter checkpoints**; collects `imatrix`
stats; exports HF safetensors or `llama-quantize`-exact GGUFs; evaluates perplexity/KLD; runs
orthogonal Procrustes residual-stream steering; and ships a zero-dep **C11 ABI + Python `ctypes`
binding** (`crates/capi`).

## Try it in 5 minutes

**Requirements.** An Apple silicon Mac, macOS 15+ expected (Metal Shading Language 3.2 is required); tested on macOS 27 / M3 Ultra only (an M4 Pro passes the FP-contract check, see the [portability notes](docs/ROADMAP.md#portability-m1-to-m5)), the Xcode Command Line Tools (`xcode-select --install`, for the linker), and the latest stable Rust (rustmlx tracks it and is tested on 1.100.1: run `rustup update` first; `Cargo.toml` enforces the floor, 1.88). Zero external crates; a release build takes about 30 s and gives a 14 MB binary. Shaders compile on the first run of each model, so the first prompt is slow (8 s for an 8B model here) and later runs start in about a second.

```sh
git clone https://github.com/kylebamboo/rustmlx.git && cd rustmlx
cargo install --path crates/rustmlx        # or: cargo build --release  (-> target/release/rustmlx)
rustmlx device-info                        # GPU, working set, FP contract

# a small chat + reasoning + tool-calling model (5.0 GB; needs ~8 GB of free memory)
mkdir -p ~/models && curl -L -o ~/models/Qwen3-8B-Q4_K_M.gguf \
  https://huggingface.co/Qwen/Qwen3-8B-GGUF/resolve/main/Qwen3-8B-Q4_K_M.gguf
rustmlx generate ~/models/Qwen3-8B-Q4_K_M.gguf "What is the capital of France?" 128
rustmlx serve --port 8080 --alias local ~/models/Qwen3-8B-Q4_K_M.gguf     # OpenAI API on 127.0.0.1
```

```sh
curl -s localhost:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"local","messages":[{"role":"user","content":"Hi"}],"max_tokens":64,"stream":true}'
# Python: pip install openai, then
#   OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="x").chat.completions.create(model="local", ...)
# Tools: add "tools":[{"type":"function","function":{...}}] to the request (OpenAI format); the reply carries
# "tool_calls" (checked on Qwen3-8B). Add /no_think to a prompt or send "reasoning_effort":"none" to skip thinking
# (Nemotron-3: "chat_template_kwargs":{"enable_thinking":false}; it recommends temperature 1.0 with thinking, 0.6 for tool calls: docs/SERVE_REFERENCE.md).
```

| Model | Files (Hugging Face) | Size | For |
|---|---|---|---|
| Qwen3-8B | `Qwen/Qwen3-8B-GGUF`: `Qwen3-8B-Q4_K_M.gguf` | 5.0 GB | chat, thinking, tool calls (the model used for the checks above) |
| Qwen3-4B | `Qwen/Qwen3-4B-GGUF`: `Qwen3-4B-Q4_K_M.gguf` | 2.5 GB | the same code path for 8-16 GB Macs (not run for this release) |
| Gemma 4 26B-A4B (vision) | `ggml-org/gemma-4-26B-A4B-it-GGUF`: `gemma-4-26B-A4B-it-Q4_0.gguf` + `unsloth/gemma-4-26B-A4B-it-GGUF`: `mmproj-BF16.gguf` | 14.6 + 1.2 GB | images; wants 24 GB or more |

Vision: `rustmlx serve --mmproj mmproj-BF16.gguf gemma-4-26B-A4B-it-Q4_0.gguf`, then send an OpenAI `image_url` part with a `data:image/jpeg;base64,...` URI (or `rustmlx generate --mmproj ... --image photo.jpg model.gguf "Describe it."`). Details, other models and limits: [docs/VISION.md](docs/VISION.md).

**Problems, questions, results:** [open an issue](https://github.com/kylebamboo/rustmlx/issues) with the model file name, the command, `rustmlx device-info` and the macOS version.

### What is supported (summary; full tables [below](#supported-architectures--formats))

| Area | Works today |
|---|---|
| Architectures (GGUF + safetensors) | Llama 3/4, Mistral, Mixtral, Phi-4, Qwen 2/2.5/3/3.5/4 (dense, MoE, hybrid), Gemma 4, DeepSeek V2/V3/R1, Kimi K2, GLM-4.7-Flash, Mistral Small 4, Muse Glimmer 1.5, Inkling 2, gpt-oss, NVIDIA Nemotron-H (Nemotron-3 Nano 30B-A3B: Mamba2 + attention + MoE), Nanbeige4.3 (looped Llama), MiniCPM5-15B-A2.5B, Liquid AI LFM2-8B-A1B (gated short conv + attention + MoE), BERT / RoBERTa / ModernBERT / Jina-v2 / NeoBERT / EuroBERT / EmbeddingGemma / T5 encoders |
| Quant formats | `F32/F16/BF16`, `Q8_0`, `Q2_K` to `Q6_K`, `Q4_0/1`, `Q5_0/1`, `IQ1` to `IQ4`, `TQ1/2`, `MXFP4`, `NVFP4`, `Q1_0/Q2_0`, `PTQ1_0`; MLX 4/8-bit; `rustmlx quantize` writes the common ones |
| Vision (`--mmproj`) | Qwen4, Gemma 4, Mistral Small 4, Muse Glimmer 1.5; JPEG, PNG, GIF, BMP, WebP |
| Tool calling | Qwen/Hermes JSON, Qwen XML, Llama, Gemma 4, DeepSeek, GLM, Mistral (all variants), Muse, Inkling 2, plus a polyfill for other templates |
| APIs | OpenAI (chat, completions, responses, embeddings, rerank), Anthropic messages, Ollama; JSON schema / GBNF grammars; multi-model router |
| Training | LoRA, QLoRA, DoRA, LoRA+, IA3, DPO/SimPO/ORPO, full fine-tune, imatrix, steering, abliteration |

### Known limitations

- Apple silicon only, one GPU; no Linux, Windows, CUDA or CPU-speed fallback (`--cpu` is a slow reference).
- Vision input is images only: no video or audio; animated WebP is refused; TGA/PSD/HDR/PNM are refused; at most 16 images per request.
- Not every architecture has vision, speculative decoding or LoRA; unsupported GGUF architectures are refused at load with a clear error.
- The Nemotron-H and LFM2 chat templates are clean-room ones (Nemotron's real-template check is not run; LFM2's real template renders identically to Python jinja2 on the committed cases). LFM2 tool calls (`<|tool_call_start|>[f(a=1)]`) are not parsed: they come back as content.
- Paged KV is not used by `serve` (each slot holds a contiguous cache); long contexts need memory (Muse 1.5: 3.5 GB of KV at 32k).
- Speed: decode is 0.7 to 1.0 of llama.cpp on most models and prefill 0.68 to 0.80 (table [above](#what-040-changed-in-speed)). The default `Fast` tier is not bit-exact against the CPU reference; `--exact` is.
- Pre-1.0: flags and the Rust API can change between minor versions ([CHANGELOG.md](CHANGELOG.md)).

## Size

`rustmlx` is a single ~14 MB binary (11 MB stripped; zero third-party crates).
It includes inference, a multi-slot OpenAI-compatible HTTP server (`rustmlx serve`), HF → GGUF conversion + quantize, `imatrix`, and full LoRA / QLoRA / DoRA / DPO training + merge.

For comparison on the same machine:
- `llama.cpp` native runtime ≈ 36 MB (plus OpenSSL)
- A Python stack that can do the same conversion + PEFT/TRL fine-tuning ≈ 3–6+ GB

The difference comes from purpose-built pure-Rust components, runtime Metal shader compilation cached on disk via `MTLBinaryArchive` (`~3.7 MB` persistent archive, sub-second warm startup), copy-on-write `mmap` weight loading (float tensors and Q4_K GGUF tensors, which are stored as the file's own bytes ([layout](docs/QUANT_LAYOUT.md)), are used in place from the mapping: no copy, resident on demand; the other block-quantised formats (Q5_K, Q6_K and Q4_0 as interleaved rows) are repacked into aligned planes by a parallel load pool; [details](docs/MAPPED_WEIGHTS.md), [repack cost](docs/moe.md#memory-what-the-repack-costs)), and a single shared engine for inference and training.

## Install and quick start

Requires Apple silicon (macOS + Metal; FP contract hardware-verified on M3 & M4 in [`docs/fp-baselines/`](docs/fp-baselines)) and the latest stable Rust (tested on 1.100.1; run `rustup update` first, the manifest enforces the floor). Zero external crates.

```sh
git clone https://github.com/kylebamboo/rustmlx.git && cd rustmlx
cargo install --path crates/rustmlx   # or: cargo build --release (-> ./target/release/rustmlx)
rustmlx device-info                   # verify GPU working set & FP contract
```

### Most common commands

```sh
# 1. Chat generation or multi-slot OpenAI HTTP server (any safetensors dir or single/split .gguf)
rustmlx generate model.gguf "What is the capital of France?"
rustmlx serve --port 8090 --slots 2 --ctx-size 32768 --alias local-llm model.gguf

# 2. QLoRA fine-tune (quantised GGUF or MLX 4/8-bit model) with cosine LR warmup + chat test
rustmlx lora-train --rank 16 --alpha 32 --lr 2e-4 --lr-schedule cosine --warmup-steps 10 \
  --steps 100 --data train.jsonl --out adapter model.gguf
rustmlx generate --adapter adapter model.gguf "Hello!"

# 3. Ordinary LoRA (dense bf16 safetensors) + merge into a standalone Hugging Face checkpoint
rustmlx lora-train --rank 16 --alpha 32 --lr 2e-4 --lr-schedule cosine --warmup-steps 10 \
  --steps 100 --data train.jsonl --out adapter --save-merged merged bf16-model-dir

# 4. End-to-end deploy: merge adapter -> collect importance matrix -> quantise to Q4_K_M GGUF
rustmlx lora-merge --base bf16-model-dir --adapter adapter --out merged
rustmlx imatrix -f calib.txt -o imatrix.gguf merged
rustmlx quantize --type q4_k_m --imatrix imatrix.gguf --input merged --output merged-q4_k_m.gguf
```

### Inference quick start (Rust)

```rust
use rustmlx::{nn::LlamaModel, tokenizer::Tokenizer, Device};

let dir = std::path::Path::new("path/to/model-dir"); // config.json, tokenizer.json, *.safetensors
let tok = Tokenizer::from_file(dir.join("tokenizer.json"))?;
let model = LlamaModel::load(dir, Device::Gpu)?;     // Device::Cpu gives the exact same bits
let ids = tok.encode("<|im_start|>user\nHi!<|im_end|>\n<|im_start|>assistant\n", false)?;
let out = model.generate_greedy(&ids, 64, &[], |_| {})?;
println!("{}", tok.decode(&out, true)?);
// Or GGUF: let g = rustmlx::gguf::Gguf::open("model.gguf", Device::Gpu)?;
//          let (tok, model) = (Tokenizer::from_gguf(&g)?, g.load_model()?);
```

### Fine-tuning quick start

Training data (`--data train.jsonl`) is one `{"prompt": "...", "response": "..."}` JSON line per example (auto-wrapped in the model's chat template, training on assistant response tokens; omit `--data` for a 3-pair smoke run):

```sh
# QLoRA with gradient accumulation, dropout & cosine decay (add --targets attn+experts on MoE)
rustmlx lora-train --rank 16 --alpha 32 --lr 2e-4 --lr-schedule cosine --warmup-steps 10 \
  --min-lr 2e-5 --dropout 0.05 --batch 1 --accum 8 --steps 100 --data train.jsonl --out adapter model.gguf

# Full-parameter dense fine-tuning (bf16/f16/f32 safetensors, f32 master weights)
rustmlx full-train --lr 1e-5 --lr-schedule cosine --warmup-steps 5 --weight-decay 0.01 \
  --freeze-embed --batch 1 --accum 8 --steps 50 --data train.jsonl --out ft-model bf16-model-dir
```

---

## Supported architectures & formats

**Fail-closed architecture contract:** `rustmlx` supports only the contracted architectures below (causal decoders, looped stacks, native MLA decoders, BERT-family encoders) under the same Tier T2 (`GPU == CPU` 0-ULP) contract. Contracted causal GGUF `general.architecture` tags (`Gguf::load_model`): `qwen2`, `qwen3`, `qwen2moe`, `qwen3moe`, `qwen35`, `qwen35moe`, `qwen4exp`, `gemma4`, `muse-glimmer`, `inkling2`, `inkling2_loop`, `llama`, `llama4`, `phi3`, `deepseek2`, `kimi_k2`, `mistral4`, `glm4_moe_lite`, `glm_moe_dsa`, `glm5next` / `glm5-next`, `kimi-linear`, `gpt-oss`, `nemotron_h`, `nemotron_h_moe`, `nanbeige`, `minicpm5_moe`, `lfm2`, `lfm2moe`, plus `mistral3` / `ministral3` (read as `llama`); contracted encoder GGUF tags (`BertModel::from_gguf`): `bert`, `nomic-bert`. **Any other GGUF architecture is refused upfront with a clear `unsupported GGUF architecture "<arch>" (supported: ...)` error.**

| Capability | Supported |
|---|---|
| **Dense architectures** | Qwen2 / Qwen2.5, Qwen3 (incl. `Qwen3-VL` text), DeepSeek-R1-Distill-Qwen (7B / 14B), Phi-4 (`Phi3ForCausalLM` safetensors & `phi3` GGUF + QLoRA, [contract](docs/FP_CONTRACT_MIXTRAL_PHI4.md)), Gemma 4 31B (`gemma4` GGUF + QLoRA), Muse-Glimmer-30B and Muse-Glimmer-1.5-30B (`muse-glimmer` GGUF 1.5 `Q4_K` with 1M context + QLoRA, [contract](docs/FP_CONTRACT_MUSE_GLIMMER.md)), Llama / Llama 3, Mistral |
| **Mamba2 hybrid (Nemotron-H)** | NVIDIA Nemotron-3 Nano 30B-A3B (`nemotron_h_moe`: 23 Mamba2 + 6 NoPE-attention + 23 sparse-MoE blocks with sigmoid routing, squared-ReLU experts and a shared expert) and dense `nemotron_h`: token-sequential Mamba2 scan kernel under the T2 contract ([contract](docs/FP_CONTRACT_NEMOTRON_H.md)); GGUF only;  reasoning flags per [SERVE_REFERENCE.md](docs/SERVE_REFERENCE.md); no LoRA, steering, speculative decoding or context shift |
| **Short-conv hybrid (LFM2)** | Liquid AI LFM2-8B-A1B (`lfm2moe`: 18 gated short-conv + 6 GQA layers with q/k norms and RoPE, 2 dense SwiGLU + 22 sigmoid-routed 32-expert MoE feed-forwards) and the dense `lfm2` layout (synthetic file only): conv state in the cache's recurrent slots, T2 contract ([contract](docs/FP_CONTRACT_LFM2.md)); GGUF only; no LoRA, steering, speculative decoding or context shift; no native tool-call family |
| **Hybrid linear attention** | Qwen3.5 / 3.6 / 3.8 & Qwen3.5-MoE (`GatedDeltaNet` + gated partial-RoPE attention + zero-centred RMSNorm; safetensors & GGUF; [details](docs/LINEAR_ATTENTION.md)) |
| **Sparse & looped MoE** | Mixtral 8x7B / 8x22B (`MixtralForCausalLM` safetensors `w1/w3/w2`, `switch_mlp`, v5 `experts.gate_up_proj` & `llama` stacked/split-expert GGUF + QLoRA, [contract](docs/FP_CONTRACT_MIXTRAL_PHI4.md)), Qwen2-MoE, Qwen3-MoE, Qwen3.5/3.6-MoE (`qwen3_5_moe` / `qwen35moe`), Qwen4-35B-A3B & Qwen3.8-Flash-Next (`qwen4exp` GGUF + QLoRA: 4-stream HC, indirect QSA indexer, N-gram PLE, and `blk.40` NextN/MTP `51.8 tok/s` lossless speculative decode, [contract](docs/FP_CONTRACT_QWEN4.md)), Gemma 4 26B-A4B (`gemma4` GGUF + `attn+mlp` QLoRA: 5:1 SWA/`k_eq_v`, parallel Dense + 128E GeGLU MoE, [contract](docs/FP_CONTRACT_GEMMA4.md)), Inkling 2 Mini (`inkling2` / `inkling2_loop` GGUF + looped QLoRA: 24L -> 48-slot looped MoE, [contract](docs/FP_CONTRACT_INKLING2.md)), Llama 4 Scout / Maverick (`llama4` GGUF + QLoRA: iRoPE + NoPE, sigmoid routing, [contract](docs/FP_CONTRACT_LLAMA4.md)), gpt-oss (`gpt-oss` GGUF: attention sinks, alternating 128-SWA / full layers, biased MXFP4 experts with SwiGLU-OAI; `gpt-4o` pre-tokenizer; `serve` renders the Harmony template, splits `analysis` into `reasoning_content`, maps `reasoning_effort` and parses `to=functions.NAME` calls, [tool format](docs/SERVE_TOOLS.md); 20B / 120B MXFP4 match llama.cpp: PPL within 0.35 % / 0.03 %, [numbers](docs/EVAL.md)) |
| **Native MLA & GLM-5.3** | DeepSeek-V2/V3/R1 (`deepseek2`), Kimi K2 (`kimi_k2`), **Mistral Small 4 119B-A6B** (`mistral4`: 128 routed experts + shared expert with softmax routing, fused `ffn_gate_up_exps`, Llama-4 query temperature from position 8192), and **GLM-4.7-Flash 30B-A3B** (`deepseek2` / `glm4_moe_lite` / `glm_moe_dsa`): weight-absorbed `W_uk`/`W_uv`, single-head compressed latent KV cache (`[B, 1, cap, d_c + d_r]`), V3 sigmoid grouped top-k MoE, T1 `simdgroup_matrix` FlashMLA prefill and Split-K decode (`45.6 tok/s` at `2k` ctx on M3 Ultra), `0-ULP` GLM-5.3 KDA / mHC / DSA, and **Kimi-Linear 48B-A3B** (`kimi-linear`: 20 KDA + 7 NoPE-MLA layers, sigmoid-routed MoE; [contract](docs/FP_CONTRACT_KIMI_LINEAR.md)); lossless `--mtp` speculative decoding with the checkpoints' own `nextn` MTP modules (loaded only when used; [MTP](docs/inference.md#multi-token-prediction-mtp-speculative-decoding)) |
| **Bidirectional encoders** | BERT (`bert` / `BertModel` / `BertForMaskedLM`), `nomic-bert`, RoBERTa / XLM-RoBERTa, ModernBERT (local bidirectional SWA + global), Jina-v2 (ALiBi), NeoBERT, EuroBERT, EmbeddingGemma (5:1 bidirectional SWA), and T5 encoder (`rustmlx embed` & `/v1/embeddings`) from SafeTensors (incl. `sentence-transformers` `1_Pooling` / `2_Dense` / `3_Dense`) & GGUF; Unigram & WordPiece tokenizers; `Pooling::{Mean, Cls, Last}`, Matryoshka truncation + L2 norm, right-padded `forward_batch` / `embed_batch`, T1 Fast-tier `BidirectionalWindow` flash prefill (`D ∈ {64, 128, 256, 512}`) avoiding `O(T²)` scratch under `ExecMode::Fast` ([BERT](docs/FP_CONTRACT_BERT.md), [encoders](docs/FP_CONTRACT_ENCODERS.md)) |
| **Vision input (`--mmproj`)** | Images in `serve` (OpenAI `image_url`, Anthropic `image`, Ollama `images`, Responses `input_image`; up to 16 per request, never persisted) and `generate --image`: Qwen4 (`qwen3vl_merger`), Gemma 4 (`gemma4v`), Mistral Small 4 (`pixtral`) and Muse Glimmer 1.5 (`muse-glimmer-1.5`, `--image-max-tokens`); per model in the router (`-m ALIAS=PATH,mmproj=PATH`); own JPEG / PNG / GIF / BMP / WebP decoders (alpha dropped, animation refused, video and audio unsupported) ([details](docs/VISION.md), [server](docs/SERVE_REFERENCE.md#image-input---mmproj)) |
| **Safetensors & tokenizers** | Dense `f32`/`f16`/`bf16` (single, HF-indexed, or `mlx-lm` shards); MoE in HF 2-D (`experts.{0..E}.*`, `block_sparse_moe.experts.{0..E}.w{1,2,3}`), v5 fused 3-D (`experts.gate_up_proj`, float only, any of the MoE model types incl. Mixtral and Qwen3.5-MoE), and `mlx-lm` 3-D (`switch_mlp.*`); MLX affine 4/8-bit (`group_size` 32/64/128); byte-level BPE & `WordPiece` (`BertNormalizer` + `BertPreTokenizer` + `BertProcessing`) `tokenizer.json` with zero-crate Unicode 16.0 NFC |
| **GGUF layouts & quants** | Single and multi-shard (`*-00001-of-0000N.gguf`); tokenizers `gpt2` (`llama-bpe`/`llama3`, `tekken`/`pixtral`, `glm4`, `llama4`, `inkling2`, `kimi-k2`, `qwen2`, `qwen35`, `qwen4`, `deepseek-r1-qwen`), `llama` (score-based SentencePiece BPE + `<0xXX>` for Mixtral / Mistral v0.1–0.2 / Llama 2 / Gemma 1–2), `gemma4` (SPM-BPE + `<0xXX>`), & `bert`/`wpm` (`▁` phantom-space WordPiece); types `F32`, `F16`, `BF16`, `Q8_0`, `Q6_K`, `Q5_K`, `Q4_K`, `Q3_K`, `Q2_K`, `Q5_0/1`, `Q4_0/1`, `IQ4_NL`, `IQ4_XS`, `IQ3_XXS`, `IQ3_S`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ1_S/M`, `TQ1_0`, `TQ2_0`, `MXFP4`, `NVFP4`, `Q1_0`, `Q2_0`, `PTQ1_0` |
| **RoPE, precision & long context** | Split-half & partial RoPE; `default`, `linear`, `dynamic`, `llama3`, `yarn` scaling; default `bf16` KV (`f32`/`f16` opt-in), `q8` (and exp. `q4`) KV, sliding-window + sinks, chunked prefill with resident scratch, Flash attention, opt-in `--f32-residual`, and opt-in `--matmul split-k` |
| **Sampling & HTTP serving** | Full `llama.cpp`-order Philox sampler chain (`--min-p`, `--top-n-sigma`, `--typical-p`, `--xtc-probability`/`--xtc-threshold`, `--dry-*`, `--repeat-penalty`/`--frequency-penalty`/`--presence-penalty`, `--mirostat 2`, [contract](docs/FP_CONTRACT_SAMPLING_EXT.md)); `rustmlx serve` (`server`) multi-slot daemon with dual-lane blocking HTTP ingress (dedicated control lane for `/health`/`/metrics`/admin, `total_slots + queue` worker sizing with `429` + `Retry-After`, blocking `accept()`, whole-request `408` read deadline) exposing **OpenAI** (`/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/embeddings`, `/v1/rerank`), **Anthropic** (`/v1/messages`, `/v1/messages/count_tokens`), and **Ollama** (`/api/chat`, `/api/generate`, `/api/embed`, `/api/tags`, `/api/ps`, `/api/version`) APIs — with lazy-activated **JSON Schema & GBNF Grammar PDA** + forced-token fast-forward ([contract](docs/FP_CONTRACT_GRAMMAR_MASK.md)), **native tool calling** (every family in the table above and in [SERVE_TOOLS.md](docs/SERVE_TOOLS.md), plus a polyfilled prompt for templates without tools; `tool_choice` `auto`/`none`/`required`/named with forced, `strict` and `auto` calls grammar-constrained to the declared tools, `auto` armed on the same triggers as llama-server; `parallel_tool_calls`; [matrix vs llama-server, Goose / Open WebUI setup](docs/SERVE_TOOLS.md)), causal `Qwen3-Embedding` & `Qwen3-Reranker` ([contract](docs/FP_CONTRACT_EMBED_RERANK.md)), cross-slot CoW Radix KV prefix caching, and lossless Prompt-Lookup + NextN/MTP speculative verification (Qwen4, DeepSeek-V3 / GLM `nextn`)  |
| **Training, `imatrix` & export** | Ordinary LoRA (`bf16`/`f16`/`f32`), QLoRA (MLX 4/8-bit & GGUF), **LoRA+** (`--loraplus-lr-ratio`), **DoRA & QDoRA** (`--dora`, `lora_magnitude_vector`), **IA³** (`--ia3`, `ia3_l`), **DPO / SimPO / ORPO** (`rustmlx dpo-train`), MoE `attn` / `experts` / `shared-expert` (`3-D switch_mlp` or `2-D PEFT`, fast MoE-LoRA decode + single-dispatch bucketed `GatherMatmulDw` backward), GGUF LoRA adapters (attention, dense MLP and MoE shared-expert `ffn_*_shexp`; packed routed experts refused), 128-row checkpointed cross-entropy, warmup + cosine/linear LR, Philox dropout, `modules_to_save`, `lora-merge`, `full-train`, native `imatrix`, and `llama-quantize`-identical GGUF export (`Q8_0`, `Q6_K`, `Q5_K_M`/`S`, `Q4_K_M`, `Q3_K_M`/`S`, `Q2_K`, `Q2_K_S` w/ `--imatrix`, `Q4_K_S`, `Q3_K_L`, `IQ4_NL`, `IQ4_XS`, `Q5_1`, `Q5_0`, `Q4_1`, `Q4_0`, `MXFP4_MOE`, `BF16`, `F16`, `F32`; `--tensor-type[-file]`, `--leave-output-tensor`) |
| **Steering** | Frozen orthogonal Procrustes residual-stream steering (`identity`, `cross-layer`, `cross-model`; [contract](docs/FP_CONTRACT_STEER.md), [results](docs/STEER_RESULTS.md)) |
| **Abliteration** | Clean-room refusal-direction probing (five estimators, T0 `f64`), zero-mutation steering, reversible rank-$k$ PEFT LoRA export (dense, MLX 4/8-bit, GGUF, MoE), norm-preserving expert-granular surgery, KL-constrained `--auto-select`, and matched-sampling `--mode verify` ([contract](docs/FP_CONTRACT_ABLITERATE.md), [flags](docs/CLI_STEER.md#2-refusal-direction-abliteration-rustmlx-abliterate--rustmlxabliterate)) |
| **C11 ABI & Python bindings** | `crates/capi` (`librustmlx_capi` `cdylib`/`staticlib`, C11/C++17 `include/rustmlx.h`, zero-dep Python `ctypes` package `crates/capi/python/rustmlx`: opaque `u64` handle registries, `catch_unwind`, `Array` + `Tokenizer` + `LlamaModel`/`KvCache` + `BertModel`; [guide](docs/capi.md)) |

---

## Which tool & parameter combination should I choose?

| Goal / Scenario | Recommended Tool & Flags | Why this combination works best |
|---|---|---|
| **Fast, deterministic chat / QA** | `rustmlx generate <model> "<prompt>" 256` *(add `--exact` or `--t2` for `0-ULP` GPU == CPU)* | Production CLIs default to **`ExecMode::Fast`** (`simdgroup_matrix` 8×8: `1.36×–1.56×` faster prefill, `7.24e-7` KLD, `100%` top-1 match); pass `--exact` / `--t2` for bit-exact research/regression parity. |
| **Natural, anti-looping creative writing or reasoning** | `rustmlx generate --temp 0.7 --min-p 0.05 --top-p 0.9 --dry-multiplier 0.8 --seed 42 <model> "<prompt>" 512` | `min-p` trims tail noise dynamically, `DRY` stops multi-token N-gram loops, and Philox RNG matches bit-for-bit on GPU & CPU. |
| **Concurrent OpenAI / Anthropic / Ollama HTTP serving (IDE / agents / RAG)** | **Qwen4 (`qwen4exp`)**: `rustmlx serve --port 8090 --slots 4 --ctx-size 32768 --mtp=3 <qwen4.gguf>` *(add `--profile batch` or `--slots 8` for high-throughput batch pipelines)*<br>**Gemma 4 / Inkling 2 / Qwen3.5 / Llama**: add `--attn flash` | Shares one `mmap`ed model across `--slots N` (up to `16` slots per batched decode pass) with continuous piggyback prefill+decode, adaptive `--profile auto\|interactive\|batch` + `--coop-prefill-chunk N`, CoW Radix prefix KV reuse (`19–50 ms` warm TTFT), zero-CB JSON Schema / GBNF masking, SHA-256 `GrammarCache`, forced-token fast-forward, `tools` in 10 tool-call formats, and Qwen4 `blk.40` MTP. Serve several models from one process with `-m ALIAS=PATH` (repeatable) or `--models-config` ([router](docs/SERVE_ROUTER.md)). |
| **Ask about an image** | `rustmlx generate --mmproj mmproj.gguf --image photo.jpg <qwen4-or-gemma4.gguf> "Describe this image." 256`<br>`rustmlx serve --mmproj mmproj.gguf <model.gguf>` + OpenAI `{"type":"image_url","image_url":{"url":"data:image/jpeg;base64,..."}}` | Same projector files as `llama-server --mmproj`; image token grids, preprocessing and positions follow the reference ([VISION.md](docs/VISION.md)). |
| **16 GB / 24 GB Mac low-memory preset (`--low-mem`)** | `rustmlx generate --low-mem <model> "<prompt>" 256` *(also on `serve`, `lora-train`, `dpo-train`)* | On `generate` / single-model `serve`: caps the idle Metal buffer pool at `256 MiB`, uses a `512` prefill chunk unless `--prefill-chunk` is given, and picks `--attn flash` and `--kv-quant q8` where the model supports them and you did not set them ([details](docs/CLI_REFERENCE.md#11-rustmlx-generate-cli-reference)). On `lora-train` / `dpo-train` it only caps the pool. |
| **Models larger than free memory, or on an external / network drive (`--prefetch`, `--no-mmap`)** | `rustmlx generate --prefetch <model.gguf> "<prompt>" 256` or `rustmlx serve --no-mmap -m <model.gguf>` | Q4_K GGUF weights are used in place from the memory-mapped file (no repack: a 15 GB MoE loads in 4 to 7 s at a 4 GB footprint instead of 14 to 24 s at 19 GB), so a model larger than free memory pages its weights from the file instead of swapping a copy. `--prefetch` asks the kernel to read the files into the page cache at open (sequential readahead for a cold first token); `--no-mmap` reads them into memory instead of mapping them, so an unplugged volume cannot raise `SIGBUS` later (costs the weights in anonymous memory and about twice the file at load). Also on `serve --models-config` and `eval-ppl` ([details](docs/MAPPED_WEIGHTS.md)). |
| **32k–128k long context (full document recall)** | `rustmlx generate --attn flash --kv-quant q8 --prefill-chunk 2048 <model> "<prompt>" 256` *(omit `--attn flash` on Qwen4 QSA)* | `--attn flash` avoids `O(T^2)` score buffers (Qwen4 QSA uses its native sparse block mask under `--attn exact`), `--kv-quant q8` halves KV RAM (`< 0.01` KLD), and `--prefill-chunk` bounds peak RAM. |
| **Unbounded chat / tight RAM budget** | `rustmlx generate --attn flash --kv-window 4096 --kv-sinks 4 --prefill-chunk 512 <model> "<prompt>" 1024` | Caps KV RAM to `sinks + window` tokens while keeping 4 sink tokens anchored after ring wrap-around. |
| **Extra precision on `BF16`/`F16` GGUF hybrids or small-batch dense prefill** | `rustmlx generate --f32-residual --matmul split-k <bf16-or-f16.gguf> "<prompt>" 256` | `--f32-residual` keeps residual accumulation in `f32` while weights stay 16-bit; `--matmul split-k` speeds tall-`K` dense matmuls (`M <= 64`). |
| **Fine-tuning to merge, ship to HF/GGUF, or compare to PEFT/Unsloth** | **Ordinary LoRA** on `bf16` safetensors:<br>`rustmlx lora-train --rank 16 --alpha 32 --lr 2e-4 --lr-schedule cosine --warmup-steps 10 --steps 100 --data train.jsonl --out ad --save-merged merged <bf16-dir>` | Exact `bf16` weights + cosine decay; merges into a standalone `bf16` HF checkpoint (one rounding of the merged weights) that decodes at full base-model speed. |
| **Fine-tuning large models (14B–109B) on one Mac** | **QLoRA / QDoRA / LoRA+** on GGUF:<br>`rustmlx lora-train --dora --loraplus-lr-ratio 8 --rank 16 --alpha 32 --lr 2e-4 --lr-schedule cosine --warmup-steps 15 --batch 1 --accum 8 --data train.jsonl --out ad <model.gguf>` | 4–8 bit base (`3x–4x` less RAM) with direct packed-weight backward, `--batch 1 --accum 8`, and 128-row chunked CE. |
| **Fine-tuning MoE models (Qwen2/3/3.5-MoE, Mixtral, Qwen4, Inkling 2, Llama 4)** | Smallest: `--targets attn` *(default)*<br>Shared FFN: `--targets attn+shared-expert`<br>Full MoE: `--targets attn+experts` *(add `--peft-experts` for HF PEFT)* | `attn` keeps adapters `~20–50 MiB`; `attn+shared-expert` adapts the always-on shared FFN (models with one: Qwen2/3.5-MoE, Qwen4, Llama 4); `attn+experts` adapts all `E` routed FFNs. Gemma 4 26B-A4B takes `attn` / `attn+mlp` only (its dense MLP; expert targets are refused). |
| **Preference alignment (DPO / ORPO / SimPO)** | `rustmlx dpo-train --loss dpo --beta 0.1 --init-adapter sft-ad --lr 5e-5 --steps 100 --data prefs.jsonl --out dpo-ad <model>` | Aligns chosen vs rejected pairs on one model in RAM (`DetachedRefGuard` for DPO, or reference-free `orpo` / `simpo`). |
| **High-rank LoRA (`r >= 32`) or heavy vocab/style shift** | `rustmlx lora-train --rank 32 --alpha 64 --rslora --train-norms --train-lm-head ...` | `--rslora` (`alpha / sqrt(r)`) stabilises high rank; `--train-norms` and `--train-lm-head` adapt output calibration in `f32`. |
| **Maximum plasticity on 0.5B–8B dense models** | `rustmlx full-train --lr 1e-5 --lr-schedule cosine --warmup-steps 5 --weight-decay 0.01 --batch 1 --accum 8 --freeze-embed --data train.jsonl --out ft-dir <bf16-dir>` | Updates all decoder matrices via `f32` masters (`~32 B/param`); `--freeze-embed` saves `10–25+ GiB` on 152k–248k vocabs. |
| **Shipping a fine-tuned model as a sharp 2–6 bit GGUF** | `rustmlx imatrix -f calib.txt -o imatrix.gguf merged`<br>`rustmlx quantize --type q4_k_m --imatrix imatrix.gguf --input merged --output model-q4km.gguf` | Native `imatrix` tracks `Σx²` (incl. 3-D MoE); pick `q2_k`/`q2_k_s` or `q3_k_m` for tight RAM, `iq4_xs`/`q4_k_m` default, `q5_k_m`/`q6_k` for coding/math. |
| **Steering a smaller model with a stronger donor (zero steps)** | `rustmlx steer --mode cross-model --donor <big> --recip <small> --donor-layer 32 --recip-layer 28 --calib prompts.txt --save-map map.safetensors` | Fits an orthogonal Procrustes map (`ScaleMode::NormRatio`, centered, `det = +1`) on `~1,000+` prompts (`+0.02`–`0.38 ms` GPU per 5-token prefill, [measured](docs/STEER_RESULTS.md#idle-gpu-end-to-end-paired-latency---bench-iters-10-t--5-alpha--05-apple-m3-ultra)). |
| **Abliteration / refusal-direction editing (zero fine-tuning)** | **Probe:** `rustmlx abliterate --mode probe --model <m> --harmful h.txt --harmless l.txt --method whitened-svd --save-dirs dirs.safetensors`<br>**Steer (no edits):** `rustmlx abliterate --mode steer --model <m> --load-dirs dirs.safetensors --target broadcast --op project-out --alpha 1.0 --eval eval.txt`<br>**Reversible LoRA (incl. 4-bit/GGUF):** `rustmlx abliterate --mode lora --model <m> --load-dirs dirs.safetensors --out abliterate-lora`<br>**Permanent edit (dense or MoE):** `rustmlx abliterate --mode excise --model <dense-dir> --load-dirs dirs.safetensors --norm-preserving --moe-experts top-k:4 --out model-abliterated` | T0 host `f64` direction extraction (`diff-in-means`, `trimmed-diff-in-means`, `pca-svd`, `whitened-svd`, rank-$k$ `subspace-svd`, + biprojection) with T2 GPU == CPU steering, reversible PEFT LoRA (rank 1, or `k` with `subspace-svd`; `--adapter`), or norm-preserving safetensors weight projection ([flags](docs/CLI_STEER.md#2-refusal-direction-abliteration-rustmlx-abliterate--rustmlxabliterate)). |

### Dual-Mode Execution (`Fast / T1` default vs `--exact` / `--t2`)

Production inference CLIs (`serve`, `generate`, `bench-*`, `eval-ppl`, `long-context`) default to **`ExecMode::Fast`** (Apple Silicon `simdgroup_matrix` 8×8 dense/GGUF/MoE/Flash-Attention prefill kernels isolated under `crates/kernels/src/msl/fast/`). Pass **`--exact`** or **`--t2`** (identical code path) for `0-ULP` `GPU == CPU` bit-identity (`2–3×` slower on GEMM-heavy prefill). Library APIs, training (`lora-train`, `dpo-train`, `full-train`, `imatrix`), autodiff, and all 95+ T2 tests remain **`ExecMode::Exact`** by default.

Idle-GPU prefill, Fast against `--exact` (M3 Ultra, `bench-prefill`): Qwen3-8B Q4_K_M 1.42x / 1.52x at 512 / 2048 tokens (`|ΔPPL| = 0.00034`, KLD `7.24e-7`, 100% top-1), Gemma 4 26B-A4B 1.53x / 1.56x, Qwen4-35B-A3B 2.9x / 2.4x, GLM-4.7-Flash 1.59x prefill and 3.06x decode. The full table is in [docs/PERFORMANCE_NOTES.md](docs/PERFORMANCE_NOTES.md).

### What 0.4.0 changed in speed

Measured against llama.cpp on the same GGUF files (M3 Ultra, f16 K/V, flash attention; ratio = rustmlx / llama.cpp, 1.00 is parity; machine shared, accurate to about 10%). Per-model tables, flags and the cells that are still behind: [docs/PERFORMANCE_MATRIX.md](docs/PERFORMANCE_MATRIX.md), per quantisation type with PPL / KLD: [docs/QUANT_MATRIX.md](docs/QUANT_MATRIX.md).

| Model (quant) | Decode ratio at 64 / 8k tokens | Prefill ratio (pp512 / pp4096) | Note |
|---|---|---|---|
| Inkling 2 Mini | 1.23 / 1.30 | 0.64 / 0.76 | ahead on decode (1.58 at 32k) |
| Muse Glimmer 1.5 (Q4_K) | 0.87 / 0.79 | 0.73 / 0.83 | decode 23.1 to 30.9 tok/s at 64 tokens; Q6_K 0.99, Q4_0 0.97 |
| Qwen4-35B-A3B | 1.00 / 0.86 | 0.89 / 0.67 | prefill 1,441 / 1,160 tok/s (about 1,440 to 1,500 at 512); 0.78 at 32k |
| GLM-4.7-Flash (Q4_K_XL, MLA) | 0.79 / 0.95 | 0.88 / 0.80 | 1.08 at 32k; the baseline build was 0.60 / 0.68 |
| Gemma 4 26B-A4B (Q4_0) | 0.83 / 0.82 | 0.75 / 0.73 | |
| Qwen3-8B (Q4_K_M) | 0.78 / 0.70 | 0.76 / 0.72 | 0.64 at 32k (attention at depth) |
| gpt-oss-20b (MXFP4) | 0.83 / 0.75 | 0.77 (pp512) | 8k decode 63 to 100 tok/s from a split-K attention kernel |

Where it is still behind: **prefill is 0.68 to 0.80 of llama.cpp on every quantisation type** (the tiled GGUF GEMM; work in progress), decode at depth trails by 0.05 to 0.15 on most dense models, and Q5_0 decode is 0.86 / 0.72. MLA decode (GLM-4.7-Flash, DeepSeek, Mistral Small 4) uses a `simdgroup_matrix` kernel from 4096 keys: GLM-4.7-Flash 52 to 56 tok/s at 8k and 27 to 36 at 32k (`RUSTMLX_MLA_SCALAR=1` restores the old kernel; Exact is unchanged). Mistral Small 4 has no recorded rustmlx decode run (only 25.7 of its 72.6 GB stays mapped). Open items: [docs/ROADMAP.md](docs/ROADMAP.md#what-remains-prioritised).

### Serving modes, benchmarks and head-to-head numbers

Long-context serving measurements, flag recommendations per model and rules of thumb: [docs/SERVE_TUNING.md](docs/SERVE_TUNING.md). Accuracy and speed against llama.cpp on a 10.9k-token extraction task: [docs/EVAL.md](docs/EVAL.md#structured-extraction-vs-llamacpp-amd-2015-04-16-8-k-109k-tokens).

---


## CLI subcommands & full parameter reference

Every subcommand runs via the single `rustmlx` binary (full flag tables, Rust API snippets, and recipes in **[docs/CLI_REFERENCE.md](docs/CLI_REFERENCE.md)**):

- **Inference & serving ([§1](docs/CLI_REFERENCE.md#1-inference--long-context-parameters)):** `rustmlx generate`, `rustmlx serve` (OpenAI- & `llama-server`-compatible multi-slot HTTP/SSE daemon, optionally a multi-model router; [server reference](docs/SERVE_REFERENCE.md), [router](docs/SERVE_ROUTER.md)), and `rustmlx long-context` (32k–128k+ harness).
- **Adapter & preference training ([§2](docs/CLI_REFERENCE.md#2-fine-tuning-peft-adapters--preference-optimization)):** `rustmlx lora-train` (LoRA, QLoRA, LoRA+, DoRA/QDoRA, IA³, `modules_to_save`), `rustmlx dpo-train` (DPO, SimPO, ORPO), and `rustmlx lora-merge`.
- **Full-parameter SFT ([§3](docs/CLI_REFERENCE.md#3-full-parameter-dense-fine-tuning-rustmlx-full-train)):** `rustmlx full-train` (dense `bf16`/`f16`/`f32` checkpoints with `f32` master weights).
- **Calibration & GGUF quantisation ([§1 of the quantize reference](docs/CLI_QUANTIZE.md)):** `rustmlx imatrix` and `rustmlx quantize` (`llama-quantize`-identical GGUF encoder & HF -> GGUF converter; a safetensors directory is quantised as it is converted, with no intermediate file).
- **Evaluation & micro-benchmarks ([§5](docs/CLI_REFERENCE.md#5-perplexity-kl-divergence-evaluation--benchmarks)):** `rustmlx eval-ppl`, `device-info`, `bench-decode`, `bench-prefill`, and `bench-long` (the repeatable rustmlx vs llama.cpp matrix is `scripts/bench_matrix.py`, [docs](docs/PERFORMANCE_MATRIX.md)).
- **Residual-stream steering ([CLI_STEER.md §1](docs/CLI_STEER.md#1-residual-stream-steering-rustmlx-steer--rustmlxsteer)):** `rustmlx steer` (frozen orthogonal Procrustes alignment).
- **Refusal-direction abliteration ([CLI_STEER.md §2](docs/CLI_STEER.md#2-refusal-direction-abliteration-rustmlx-abliterate--rustmlxabliterate), [contract](docs/FP_CONTRACT_ABLITERATE.md)):** `rustmlx abliterate` (`--mode probe|steer|lora|excise|verify`, `--method diff-in-means|trimmed-diff-in-means|pca-svd|whitened-svd|subspace-svd`, `--rank K`, `--auto-select --max-kl 0.08`, `--moe-experts none|all|top-k:K|thresh:T`, `--report-json`).

**Flags added since v0.3.1** (none removed or renamed; all in `--help`; full tables in [CLI_REFERENCE.md](docs/CLI_REFERENCE.md), [SERVE_REFERENCE.md](docs/SERVE_REFERENCE.md) and [CLI_QUANTIZE.md](docs/CLI_QUANTIZE.md)):

- **`generate`:** `--mmproj PATH`, `--image FILE` (repeatable), `--prefetch`, `--no-mmap`.
- **`serve`:** `--mmproj PATH` (per model in the router: `-m ALIAS=PATH,mmproj=PATH`), `--image-min-tokens N` / `--image-max-tokens N`, `--prefetch`, `--no-mmap`, `--slots auto`, `--profile auto|interactive|batch`, `--coop-prefill-chunk N`, `--models-config FILE`, `--memory-budget BYTES`, `--lora-scaled PATH:SCALE`, `--cache-disk DIR` (+ `-max-size`, `-min-tokens`), `--context-shift` / `--keep N`, `--metrics`.
- **`quantize`:** `--tensor-type NAME=TYPE`, `--tensor-type-file FILE`, `--leave-output-tensor`, `--output-tensor-type T`, `--token-embedding-type T`; new types `q4_1`, `q4_k_s`, `q3_k_l`, `mxfp4_moe`.
- **Environment:** `RUSTMLX_MLA_SCALAR=1` (old MLA decode kernel, for A/B runs); `RUSTMLX_GPU_CACHE_LIMIT_GB`, `RUSTMLX_GPU_CACHE_DIR`, `RUSTMLX_GPU_CACHE_PRUNE=1` (shader-archive cache lint in `make lint`, [developing.md](docs/developing.md)).

---

## 7. Runtime, memory pool & profiling API (`rustmlx` & `rustmlx::alloc`)

| API Function / Type | Default / Behaviour | When to use |
|---|---|---|
| `Device::Gpu` / `Device::Cpu`, `array.on(dev)` | Explicit device; zero-copy unified memory | Run on `Device::Gpu`; use `Device::Cpu` for bit-exact reference checks. |
| `rustmlx::verify_fp_contract()` / `device_info()` | Probes FTZ, RNE, FMA, owned `exp`/`log`, caps | Startup hardware cap & FP contract check. |
| `rustmlx::eval(&[&a])` / `eval_with(roots, opts)` | Lazy DAG eval with MSL fusion (`fuse: true`) | Materialise lazy arrays at step boundaries (`fuse: false` for unfused benches). |
| `alloc::set_max_cached_bytes(bytes)` / `clear_cache()` | Idle pool cap `min(4 GiB, RAM / 16)` | Raise on heavy prefills; `clear_cache()` between sequential model loads. |
| `alloc::live_bytes()`, `peak_bytes()`, `reset_peak()`; `owned_bytes()`, `peak_owned_bytes()`, `mapped_bytes()` | Page-accurate unified-memory accounting: `live = owned + mapped` (mapped: zero-copy weight files, whole; `LlamaModel::weight_bytes_split()` gives a model's `(owned, mapped)` weight bytes, mapped counting only the tensors viewed in place) | `reset_peak()` before a loop and `peak_owned_bytes()` (or `peak_bytes()`, mapping included) after for high-water marks. |
| `alloc::set_kernel_profile(true)` / `kernel_profile()` | Metal GPU timestamps (`gpu_seconds()`, `dispatches()`) | Profile kernel bottlenecks without Xcode (`(class, count, gpu_secs)`). |
| `fusion_cache_stats()` / `plan_cache_stats()` | Pipeline & execution-plan cache counters | Confirm steady-state steps hit cached plans (`0` recompiles/step). |

---

## Guides & specifications

- [CLI & Rust API reference](docs/CLI_REFERENCE.md) — complete flag tables and code examples for all `rustmlx` commands
- [Quantize & imatrix reference](docs/CLI_QUANTIZE.md) — flags and Rust API for `rustmlx imatrix` and `rustmlx quantize`
- [Server reference](docs/SERVE_REFERENCE.md), [multi-model router](docs/SERVE_ROUTER.md) & [KV persistence](docs/SERVE_PERSISTENCE.md) — `rustmlx serve` flags, endpoints, tool calling ([vs llama-server, Goose / Open WebUI](docs/SERVE_TOOLS.md)), `-m ALIAS=PATH` / `--models-config`
- [Steering & abliteration CLI](docs/CLI_STEER.md) — `rustmlx steer` and `rustmlx abliterate` flag tables and Rust API
- [C11 ABI & Python bindings](docs/capi.md) — `librustmlx_capi`, `include/rustmlx.h`, and zero-dependency Python `ctypes` usage
- [Vision input (`--mmproj`)](docs/VISION.md) — image decoding, projector encoders, how image embeddings enter Qwen4 and Gemma 4, parity numbers
- [Performance matrix vs llama.cpp](docs/PERFORMANCE_MATRIX.md) — repeatable prefill / decode matrix on the local models (`scripts/bench_matrix.py`), baseline and MLA decode profile
- [Inference & long context](docs/inference.md) — safetensors & GGUF loading, BERT embeddings, KV cache modes, memory limits
- [LoRA, QLoRA & merging](docs/lora.md) — `bf16` LoRA vs QLoRA, DoRA, LoRA+, IA³, DPO, `lora-merge`, full fine-tuning
- [Unsloth & PEFT interop](docs/unsloth.md) & [PEFT technical reference](docs/LORA_INTEROP.md) — exchanging adapters and merged checkpoints with HF `peft` and Unsloth
- [Mixture of experts](docs/moe.md) — MoE safetensors & GGUF loading, routing, and MoE LoRA / QLoRA
- [Hybrid linear attention](docs/LINEAR_ATTENTION.md) — Qwen3.5 `GatedDeltaNet` recurrence, checkpointing, and LoRA backward
- [Quantising models](docs/quantize-guide.md), [Quantiser research](docs/QUANTIZE.md) & [Safetensors -> GGUF](docs/QUANTIZE_SAFETENSORS.md) — `rustmlx imatrix` and `llama-quantize`-identical GGUF encoding
- [Residual-stream steering](docs/STEER_RESULTS.md) — orthogonal Procrustes alignment experiments, scaling curves, and latency
- [Refusal-direction abliteration](docs/FP_CONTRACT_ABLITERATE.md) — T0 `f64` estimators (`diff-in-means`, `trimmed-diff-in-means`, `pca-svd`, `whitened-svd`, `subspace-svd`), directional steering, rank-1 / rank-$k$ LoRA export, MoE expert-granular surgery, and per-architecture support
- [Output quality vs llama.cpp](docs/EVAL.md) — perplexity and KL-divergence methodology and measurements
- [The bit-exact contract](docs/contract.md) & [Full FP specification](docs/FP_CONTRACT.md) — T0–T3 tiers, floating-point rules and companion contracts
- [Matmul tuning inside T2](docs/MATMUL_TUNING.md) — dense prefill / training matmul headroom study
- [Quantised weight row layout](docs/QUANT_LAYOUT.md) — Q4_K (the file's bytes), Q5_K, Q6_K and Q4_0 interleaved rows, the decode matvec kernels, consumers audited, per-type measurements (which types were not ported and why)
- [Quant matrix](docs/QUANT_MATRIX.md) — speed, perplexity and KL vs llama.cpp per GGUF type
- [Weights used in place from the mapped file](docs/MAPPED_WEIGHTS.md) — Q4_K GGUF tensors served by the mapping (no repack), accounting, `--prefetch` / `--no-mmap`, SIGBUS and external-drive notes, measurements
- [Muse decode fusions](docs/MUSE_DECODE_FUSION.md) — fused norm pairs and the attention-gate fold in the Fast tier, numerics and measurements
- [Serving benchmarks & tuning](docs/SERVE_TUNING.md) — per-model `serve` flags, long-context numbers, rules of thumb
- [Changelog](CHANGELOG.md) & [Releasing](docs/RELEASING.md) — what changed per version, and the release checklist
- [Test fixture provenance](docs/FIXTURES.md) — where every committed fixture comes from, third-party items flagged
- [Developing rustmlx](docs/developing.md), [Roadmap](docs/ROADMAP.md) & [Next plan](docs/PLAN_NEXT.md) — crate architecture, engineering rules, and benchmarks

---

## Acknowledgments

- Thanks to **Paul H.** for contributing the Apple M4 ([`Apple-M4-Pro__macos-27.0.1-26A434.txt`](docs/fp-baselines/Apple-M4-Pro__macos-27.0.1-26A434.txt)) floating-point contract hardware baseline.
