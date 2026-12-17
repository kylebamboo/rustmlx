# rustmlx

A pure-Rust, zero-dependency ML runtime for Apple silicon (Metal) with a **bit-exact** contract:
every GPU kernel equals a pure-Rust CPU reference bit for bit across inference, calibration, and
training. Loads Llama (incl. Llama 4), Mistral, Mixtral, Phi-4, DeepSeek (V2/V3/R1 MLA & R1-Distill),
Kimi K2, GLM-4.7-Flash / GLM-5.3 (MLA/KDA/mHC/DSA), Qwen (dense, hybrid linear-attention, sparse MoE,
Qwen4), Gemma 4, Muse-Glimmer, Inkling 2, and BERT / `nomic-bert` encoders from HF / MLX safetensors
or single/multi-shard GGUF files; runs
128k+ inference and Matryoshka embeddings; trains **LoRA, QLoRA, LoRA+, DoRA, QDoRA, IA³,
DPO / SimPO / ORPO preference adapters, and full-parameter checkpoints**; collects `imatrix`
stats; exports HF safetensors or `llama-quantize`-exact GGUFs; evaluates perplexity/KLD; runs
orthogonal Procrustes residual-stream steering; and ships a zero-dep **C11 ABI + Python `ctypes`
binding** (`crates/capi`).

## Size

`rustmlx` is a single ~5 MB binary (zero third-party crates).
It includes inference, a multi-slot OpenAI-compatible HTTP server (`rustmlx serve`), HF → GGUF conversion + quantize, `imatrix`, and full LoRA / QLoRA / DoRA / DPO training + merge.

For comparison on the same machine:
- `llama.cpp` native runtime ≈ 36 MB (plus OpenSSL)
- A Python stack that can do the same conversion + PEFT/TRL fine-tuning ≈ 3–6+ GB

The difference comes from purpose-built pure-Rust components, runtime Metal shader compilation cached on disk via `MTLBinaryArchive` (`~3.7 MB` persistent archive, sub-second warm startup), zero-copy page-aligned `mmap` GGUF loading (`~2–3 s` cold load on 30B–35B models), and a single shared engine for inference and training.

## Install and quick start

Requires Apple silicon (macOS + Metal; FP contract hardware-verified on M3 & M4 in [`docs/fp-baselines/`](docs/fp-baselines)) and stable Rust. Zero external crates.

```sh
git clone https://github.com/kylebamboo/rustmlx.git && cd rustmlx
cargo install --path crates/rustmlx   # or: cargo build --release (-> ./target/release/rustmlx)
rustmlx device-info                   # verify GPU working set & FP contract
```

*(Every `rustmlx <cmd>` also runs as `cargo run --release -p rustmlx -- <cmd> ...` or `--example <cmd_snake> -- ...`.)*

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

**Fail-closed architecture contract:** `rustmlx` supports only the contracted architectures below — covering causal decoders, looped (`inkling2_loop`) stacks, native MLA decoders, and bidirectional BERT encoders (`BertModel`) under the same Tier T2 (`GPU == CPU` 0-ULP) contract. Contracted causal GGUF `general.architecture` tags (`Gguf::load_model`): `qwen2`, `qwen3`, `qwen2moe`, `qwen3moe`, `qwen35`, `qwen35moe`, `qwen4exp`, `gemma4`, `muse-glimmer`, `inkling2`, `inkling2_loop`, `llama`, `llama4`, `phi3`, `deepseek2`, `kimi_k2`, `glm4_moe_lite`, `glm_moe_dsa`; contracted encoder GGUF tags (`BertModel::from_gguf`): `bert`, `nomic-bert`. **Any other GGUF architecture is refused upfront with a clear `unsupported GGUF architecture "<arch>" (supported: ...)` error.**

| Capability | Supported |
|---|---|
| **Dense architectures** | Qwen2 / Qwen2.5, Qwen3 (incl. `Qwen3-VL` text), DeepSeek-R1-Distill-Qwen (7B / 14B), Phi-4 (`Phi3ForCausalLM` safetensors & `phi3` GGUF + QLoRA, [contract](docs/FP_CONTRACT_MIXTRAL_PHI4.md)), Gemma 4 31B (`gemma4` GGUF + QLoRA), Muse-Glimmer-30B (`muse-glimmer` GGUF + QLoRA incl. `attn_gate`, [contract](docs/FP_CONTRACT_MUSE_GLIMMER.md)), Llama / Llama 3, Mistral |
| **Hybrid linear attention** | Qwen3.5 / 3.6 / 3.8 & Qwen3.5-MoE (`GatedDeltaNet` + gated partial-RoPE attention + zero-centred RMSNorm; safetensors & GGUF; [details](docs/LINEAR_ATTENTION.md)) |
| **Sparse & looped MoE** | Mixtral 8x7B / 8x22B (`MixtralForCausalLM` safetensors `w1/w3/w2`, `switch_mlp`, v5 `experts.gate_up_proj` & `llama` stacked/split-expert GGUF + QLoRA, [contract](docs/FP_CONTRACT_MIXTRAL_PHI4.md)), Qwen2-MoE, Qwen3-MoE, Qwen3.5/3.6-MoE (`qwen3_5_moe` / `qwen35moe`), Qwen4-35B-A3B & Qwen3.8-Flash-Next (`qwen4exp` GGUF + QLoRA: 4-stream HC, indirect QSA indexer, N-gram PLE, and `blk.40` NextN/MTP `51.8 tok/s` lossless speculative decode, [contract](docs/FP_CONTRACT_QWEN4.md)), Gemma 4 26B-A4B (`gemma4` GGUF + `attn+mlp` QLoRA: 5:1 SWA/`k_eq_v`, parallel Dense + 128E GeGLU MoE, [contract](docs/FP_CONTRACT_GEMMA4.md)), Inkling 2 Mini (`inkling2` / `inkling2_loop` GGUF + looped QLoRA: 24L -> 48-slot looped MoE, [contract](docs/FP_CONTRACT_INKLING2.md)), Llama 4 Scout / Maverick (`llama4` GGUF + QLoRA: iRoPE + NoPE, sigmoid routing, [contract](docs/FP_CONTRACT_LLAMA4.md)) |
| **Native MLA & GLM-5.3** | DeepSeek-V2/V3/R1 (`deepseek2`), Kimi K2 (`kimi_k2`), and **GLM-4.7-Flash 30B-A3B** (`deepseek2` / `glm4_moe_lite` / `glm_moe_dsa`): weight-absorbed `W_uk`/`W_uv`, single-head compressed latent KV cache (`[B, 1, cap, d_c + d_r]`), V3 sigmoid grouped top-k MoE, T1 `simdgroup_matrix` FlashMLA prefill + single-pass `vec4` Split-K decode (`45.6 tok/s` at `2k` ctx on M3 Ultra), plus `0-ULP` GLM-5.3 KDA channel-wise decay, mHC Sinkhorn-Knopp residual mixer, and DSA + IndexShare sparse latent attention |
| **Bidirectional encoders** | BERT (`bert` / `BertModel` / `BertForMaskedLM`, learned positional + token-type embeddings, owned 2-region `erf`/`gelu_erf`) & `nomic-bert` (`nomic-bert` / `nomic_bert`, NeoX RoPE + SwiGLU + post-LN) from SafeTensors (incl. `sentence-transformers` `1_Pooling` / `2_Dense`) & GGUF; `Pooling::{Mean, Cls, Last}`, Matryoshka truncation + L2 norm, right-padded `forward_batch` ([contract](docs/FP_CONTRACT_BERT.md)) |
| **Safetensors & tokenizers** | Dense `f32`/`f16`/`bf16` (single, HF-indexed, or `mlx-lm` shards); MoE in HF 2-D (`experts.{0..E}.*`, `block_sparse_moe.experts.{0..E}.w{1,2,3}`), v5 fused 3-D (`experts.gate_up_proj`), and `mlx-lm` 3-D (`switch_mlp.*`); MLX affine 4/8-bit (`group_size` 32/64/128); byte-level BPE & `WordPiece` (`BertNormalizer` + `BertPreTokenizer` + `BertProcessing`) `tokenizer.json` with zero-crate Unicode 16.0 NFC |
| **GGUF layouts & quants** | Single and multi-shard (`*-00001-of-0000N.gguf`); tokenizers `gpt2` (`llama-bpe`/`llama3`, `glm4`, `llama4`, `inkling2`, `qwen2`, `qwen35`, `qwen4`, `deepseek-r1-qwen`), `llama` (score-based SentencePiece BPE + `<0xXX>` for Mixtral / Mistral v0.1–0.2 / Llama 2 / Gemma 1–2), `gemma4` (SPM-BPE + `<0xXX>`), & `bert`/`wpm` (`▁` phantom-space WordPiece); types `F32`, `F16`, `BF16`, `Q8_0`, `Q6_K`, `Q5_K`, `Q4_K`, `Q3_K`, `Q2_K`, `Q5_0`, `Q5_1`, `Q4_0`, `Q4_1`, `IQ4_NL`, `IQ4_XS`, `IQ3_XXS`, `IQ3_S`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S` (`IQ1_*`/`TQ*`/`MXFP4`/`NVFP4` refused) |
| **RoPE, precision & long context** | Split-half & partial RoPE; `default`, `linear`, `dynamic`, `llama3`, `yarn` scaling; default `bf16` KV (`f32`/`f16` opt-in), `q8` (and exp. `q4`) KV, sliding-window + sinks, chunked prefill with resident scratch, Flash attention, opt-in `--f32-residual`, and opt-in `--matmul split-k` |
| **Sampling & HTTP serving** | Full `llama.cpp`-order Philox sampler chain (`--min-p`, `--top-n-sigma`, `--typical-p`, `--xtc-probability`/`--xtc-threshold`, `--dry-*`, `--repeat-penalty`/`--frequency-penalty`/`--presence-penalty`, `--mirostat 2`, [contract](docs/FP_CONTRACT_SAMPLING_EXT.md)); `rustmlx serve` (`server`, `llama-server`) multi-slot daemon exposing **OpenAI** (`/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, `/v1/rerank`), **Anthropic** (`/v1/messages`, `/v1/messages/count_tokens`), and **Ollama** (`/api/chat`, `/api/generate`, `/api/embed`, `/api/tags`, `/api/ps`, `/api/version`) APIs — with lazy-activated **JSON Schema & GBNF Grammar PDA** + forced-token fast-forward ([contract](docs/FP_CONTRACT_GRAMMAR_MASK.md)), **3-family native tool calling** (Qwen JSON `<tool_call>`, Qwen4 XML `<function=...>`, Llama `<|python_tag|>`), causal `Qwen3-Embedding` & `Qwen3-Reranker` ([contract](docs/FP_CONTRACT_EMBED_RERANK.md)), cross-slot CoW Radix KV prefix caching, and lossless Prompt-Lookup + Qwen4 `blk.40` MTP speculative verification (`56–59 tok/s` JSON / `52 tok/s` prose on 35B Qwen4, `79 tok/s` on 26B Gemma 4 on M3 Ultra) |
| **Training, `imatrix` & export** | Ordinary LoRA (`bf16`/`f16`/`f32`), QLoRA (MLX 4/8-bit & GGUF), **LoRA+** (`--loraplus-lr-ratio`), **DoRA & QDoRA** (`--dora`, `lora_magnitude_vector`), **IA³** (`--ia3`, `ia3_l`), **DPO / SimPO / ORPO** (`rustmlx dpo-train`), MoE `attn` / `experts` / `shared-expert` (`3-D switch_mlp` or `2-D PEFT`, fast MoE-LoRA decode + single-dispatch bucketed `GatherMatmulDw` backward), 128-row checkpointed cross-entropy, warmup + cosine/linear LR, Philox dropout, `modules_to_save`, `lora-merge`, `full-train`, native `imatrix`, and `llama-quantize`-identical GGUF export (`Q8_0`, `Q6_K`, `Q5_K_M`/`S`, `Q4_K_M`, `Q3_K_M`/`S`, `Q2_K`, `Q2_K_S` w/ `--imatrix`, `IQ4_NL`, `IQ4_XS`, `Q5_1`, `Q5_0`, `Q4_0`, `BF16`, `F16`, `F32`) |
| **Steering** | Frozen orthogonal Procrustes residual-stream steering (`identity`, `cross-layer`, `cross-model`; dense or QR-factored, zero overhead when `steer: None`; [contract](docs/FP_CONTRACT_STEER.md), [results](docs/STEER_RESULTS.md)) |
| **Abliteration** | Clean-room refusal-direction probing (`diff-in-means`, `trimmed-diff-in-means`, `pca-svd`, `whitened-svd`, rank-$k$ `subspace-svd` + `MultiBiproject`, T0 `f64`), zero-mutation `ProjectOut` / `ProjectOutSubspace` / `AddDirection` steering, reversible rank-$k$ PEFT LoRA export (dense, MLX 4/8-bit, GGUF, MoE `shared_expert`), norm-preserving dense/MoE expert-granular surgery, 2-stage KL-constrained `--auto-select`, and matched-sampling `--mode verify` (`KL`, top-1, refusal/injection ASR, repetition guard, chunked PPL, JSON report; [contract](docs/FP_CONTRACT_ABLITERATE.md)) |
| **C11 ABI & Python bindings** | `crates/capi` (`librustmlx_capi` `cdylib`/`staticlib`, C11/C++17 `include/rustmlx.h`, zero-dep Python `ctypes` package `crates/capi/python/rustmlx`: opaque `u64` handle registries, `catch_unwind`, `Array` + `Tokenizer` + `LlamaModel`/`KvCache` + `BertModel`; [guide](docs/capi.md)) |

---

## Which tool & parameter combination should I choose?

| Goal / Scenario | Recommended Tool & Flags | Why this combination works best |
|---|---|---|
| **Fast, deterministic chat / QA** | `rustmlx generate <model> "<prompt>" 256` *(add `--exact` or `--t2` for `0-ULP` GPU == CPU)* | Production CLIs default to **`ExecMode::Fast`** (`simdgroup_matrix` 8×8: `1.36×–1.56×` faster prefill, `7.24e-7` KLD, `100%` top-1 match); pass `--exact` / `--t2` for bit-exact research/regression parity. |
| **Natural, anti-looping creative writing or reasoning** | `rustmlx generate --temp 0.7 --min-p 0.05 --top-p 0.9 --dry-multiplier 0.8 --seed 42 <model> "<prompt>" 512` | `min-p` trims tail noise dynamically, `DRY` stops multi-token N-gram loops, and Philox RNG matches bit-for-bit on GPU & CPU. |
| **Concurrent OpenAI / Anthropic / Ollama HTTP serving (IDE / agents / RAG)** | **Qwen4 (`qwen4exp`)**: `rustmlx serve --port 8090 --slots 2 --ctx-size 32768 --mtp=3 <qwen4.gguf>`<br>**Gemma 4 / Inkling 2 / Qwen3.5 / Llama**: add `--attn flash` | Shares one `mmap`ed model across `--slots N` with CoW Radix prefix KV reuse (`0.38–0.69 s` warm 14k TTFT), zero-CB unified-memory JSON Schema / GBNF masking, SHA-256 `GrammarCache`, forced-token fast-forward, 3-family `tools`, and Qwen4 `blk.40` MTP. |
| **16 GB / 24 GB Mac low-memory preset (`--low-mem`)** | `rustmlx generate --low-mem <model> "<prompt>" 256` *(also on `serve`, `lora-train`, `dpo-train`)* | Caps the Metal buffer pool to `256 MiB`, sets `prefill_chunk = 512`, and enables `--attn flash --kv-quant q8` on supported models. |
| **32k–128k long context (full document recall)** | `rustmlx generate --attn flash --kv-quant q8 --prefill-chunk 2048 <model> "<prompt>" 256` *(omit `--attn flash` on Qwen4 QSA)* | `--attn flash` avoids `O(T^2)` score buffers (Qwen4 QSA uses its native sparse block mask under `--attn exact`), `--kv-quant q8` halves KV RAM (`< 0.01` KLD), and `--prefill-chunk` bounds peak RAM. |
| **Unbounded chat / tight RAM budget** | `rustmlx generate --attn flash --kv-window 4096 --kv-sinks 4 --prefill-chunk 512 <model> "<prompt>" 1024` | Caps KV RAM to `sinks + window` tokens while keeping 4 sink tokens anchored after ring wrap-around. |
| **Extra precision on `BF16`/`F16` GGUF hybrids or small-batch dense prefill** | `rustmlx generate --f32-residual --matmul split-k <bf16-or-f16.gguf> "<prompt>" 256` | `--f32-residual` keeps residual accumulation in `f32` while weights stay 16-bit; `--matmul split-k` speeds tall-`K` dense matmuls (`M <= 64`). |
| **Fine-tuning to merge, ship to HF/GGUF, or compare to PEFT/Unsloth** | **Ordinary LoRA** on `bf16` safetensors:<br>`rustmlx lora-train --rank 16 --alpha 32 --lr 2e-4 --lr-schedule cosine --warmup-steps 10 --steps 100 --data train.jsonl --out ad --save-merged merged <bf16-dir>` | Exact `bf16` weights + cosine decay; merges into a standalone `bf16` HF checkpoint with 24-token greedy parity and full decode speed. |
| **Fine-tuning large models (14B–109B) on one Mac** | **QLoRA / QDoRA / LoRA+** on GGUF:<br>`rustmlx lora-train --dora --loraplus-lr-ratio 8 --rank 16 --alpha 32 --lr 2e-4 --lr-schedule cosine --warmup-steps 15 --batch 1 --accum 8 --data train.jsonl --out ad <model.gguf>` | 4–8 bit base (`3x–4x` less RAM) with direct packed-weight backward, `--batch 1 --accum 8`, and 128-row chunked CE. |
| **Fine-tuning MoE models (Qwen2/3/3.5-MoE, Qwen4, Gemma 4, Inkling 2, Llama 4)** | Smallest: `--targets attn` *(default)*<br>Shared FFN: `--targets attn+shared-expert`<br>Full MoE: `--targets attn+experts` *(add `--peft-experts` for HF PEFT)* | `attn` keeps adapters `~20–50 MiB`; `attn+shared-expert` adapts the always-on shared FFN; `attn+experts` adapts all `E` routed FFNs. |
| **Preference alignment (DPO / ORPO / SimPO)** | `rustmlx dpo-train --loss dpo --beta 0.1 --init-adapter sft-ad --lr 5e-5 --steps 100 --data prefs.jsonl --out dpo-ad <model>` | Aligns chosen vs rejected pairs on one model in RAM (`DetachedRefGuard` for DPO, or reference-free `orpo` / `simpo`). |
| **High-rank LoRA (`r >= 32`) or heavy vocab/style shift** | `rustmlx lora-train --rank 32 --alpha 64 --rslora --train-norms --train-lm-head ...` | `--rslora` (`alpha / sqrt(r)`) stabilises high rank; `--train-norms` and `--train-lm-head` adapt output calibration in `f32`. |
| **Maximum plasticity on 0.5B–8B dense models** | `rustmlx full-train --lr 1e-5 --lr-schedule cosine --warmup-steps 5 --weight-decay 0.01 --batch 1 --accum 8 --freeze-embed --data train.jsonl --out ft-dir <bf16-dir>` | Updates all decoder matrices via `f32` masters (`~32 B/param`); `--freeze-embed` saves `10–25+ GiB` on 152k–248k vocabs. |
| **Shipping a fine-tuned model as a sharp 2–6 bit GGUF** | `rustmlx imatrix -f calib.txt -o imatrix.gguf merged`<br>`rustmlx quantize --type q4_k_m --imatrix imatrix.gguf --input merged --output model-q4km.gguf` | Native `imatrix` tracks `Σx²` (incl. 3-D MoE); pick `q2_k`/`q2_k_s` or `q3_k_m` for tight RAM, `iq4_xs`/`q4_k_m` default, `q5_k_m`/`q6_k` for coding/math. |
| **Steering a smaller model with a stronger donor (zero steps)** | `rustmlx steer --mode cross-model --donor <big> --recip <small> --donor-layer 32 --recip-layer 28 --calib prompts.txt --save-map map.safetensors` | Fits an orthogonal Procrustes map (`ScaleMode::NormRatio`, centered, `det = +1`) on `~1,000+` prompts (`+0.1 ms` latency). |
| **Abliteration / refusal-direction editing (zero fine-tuning)** | **Probe:** `rustmlx abliterate --mode probe --model <m> --harmful h.txt --harmless l.txt --method whitened-svd --save-dirs dirs.safetensors`<br>**Steer (no edits):** `rustmlx abliterate --mode steer --model <m> --load-dirs dirs.safetensors --target broadcast --op project-out --alpha 1.0 --eval eval.txt`<br>**Reversible LoRA (incl. 4-bit/GGUF):** `rustmlx abliterate --mode lora --model <m> --load-dirs dirs.safetensors --out abliterate-lora`<br>**Permanent edit (dense or MoE):** `rustmlx abliterate --mode excise --model <dense-dir> --load-dirs dirs.safetensors --norm-preserving --moe-experts top-k:4 --out model-abliterated` | T0 host `f64` direction extraction (`diff-in-means`, `pca-svd`, `whitened-svd` + biprojection) with T2 GPU == CPU steering, reversible rank-1 PEFT LoRA (`--adapter`), or norm-preserving safetensors weight projection. |

### Dual-Mode Execution (`Fast / T1` default vs `--exact` / `--t2`)

Production inference CLIs (`serve`, `generate`, `bench-*`, `eval-ppl`, `long-context`) default to **`ExecMode::Fast`** (Apple Silicon `simdgroup_matrix` 8×8 dense/GGUF/MoE/Flash-Attention prefill kernels isolated under `crates/kernels/src/msl/fast/`). Pass **`--exact`** or **`--t2`** (identical code path) for `0-ULP` `GPU == CPU` bit-identity (`2–3×` slower on GEMM-heavy prefill). Library APIs, training (`lora-train`, `dpo-train`, `full-train`, `imatrix`), autodiff, and all 95+ T2 tests remain **`ExecMode::Exact`** by default.

Idle-GPU A/B prefill measurements on Apple M3 Ultra (`bench-prefill`, warm best wall & GPU time; `--t2` hash bit-identical to `--exact`):

| Model | Length | Fast (T1 default) GPU / Wall | Exact (`--exact`/`--t2`) GPU / Wall | GPU Speedup | Quality (`eval-ppl`, 1,020 tok) |
|---|---|---|---|---|---|
| **Qwen3-8B** (`Q4_K_M`) | 512 / 2048 | `841 ms` (`602 tok/s`) / `2995 ms` (`666 tok/s`) | `1194 ms` (`419 tok/s`) / `4564 ms` (`440 tok/s`) | **1.42× / 1.52×** | `|ΔPPL| = 0.00034`, `KLD = 7.24e-7`, `100.0%` top-1 |
| **Gemma 4 26B-A4B** (`Q4_0`) | 512 / 2048 | `597 ms` (`834 tok/s`) / `2011 ms` (`887 tok/s`) | `915 ms` (`548 tok/s`) / `3139 ms` (`616 tok/s`) | **1.53× / 1.56×** | — |
| **Qwen4-35B-A3B** (`UD-Q6_K_XL`) | 512 / 2048 | `781 ms` (`628 tok/s`) / `2168 ms` (`764 tok/s`) | `1060 ms` (`354 tok/s`) / `2967 ms` (`598 tok/s`) | **1.36× / 1.37×** | — |
| **GLM-4.7-Flash 30B-A3B** (`UD-Q4_K_XL`, MLA) | 2048 prefill / 2k decode | `6.40s` BF16 (`320 tok/s`) / **`45.6 tok/s`** | `10.17s` (`201 tok/s`) / `14.9 tok/s` | **1.59× prefill / 3.06× decode** | 100% 64-tok parity (`F32`/`BF16`/`F16` KV) |

### Serving modes, long-context benchmarks & when humans should use each

Measured on Apple M3 Ultra (`rustmlx serve --slots 2 --ctx-size 32768`, ~13.5k–14.1k prompt tokens, `temperature = 0.3`, `0-ULP` bit-exact GPU == CPU contract):

| Model & Checkpoint | Recommended `serve` Flags | Cold ~14k Prefill | Warm ~14k TTFT (Radix KV Hit) | ~14k `json_schema` Decode | ~14k Free-Form Prose Decode | Best Human Use Case |
|---|---|---|---|---|---|---|
| **Qwen4-35B-A3B** (`UD-Q6_K_XL`, 28.7 GiB) | `--mtp=3` *(default; keep `--attn exact`)* | **430–454 tok/s** (`30.1–31.8 s`) | **0.37–0.44 s** (`13,665` cached) | **58.6–64.6 tok/s** | **56.3 tok/s** | Highest quality 35B MoE coding, tool-calling agents, and structured 10-K / RAG extraction on 48 GB+ Macs (`+39%–67%` faster than `--no-mtp`). |
| **Qwen4-35B-A3B** (`UD-Q6_K_XL`, 28.7 GiB) | `--no-mtp` *(keep `--attn exact`)* | **454 tok/s** (`30.1 s`) | **0.37–0.38 s** (`13,665` cached) | **38.7–39.4 tok/s** *(0-ULP identical tokens to `--mtp=3`)* | **40.6 tok/s** | Very high-temperature (`temp >= 1.2`) creative prose where greedy draft acceptance drops, or `--adapter` LoRA serving. |
| **Gemma 4 26B-A4B** (`Q4_0`, 13.6 GiB) | `--attn flash` | **508–552 tok/s** (`25.6–27.8 s`) | **0.38–0.41 s** (`14,096` cached) | **46.7–86.7 tok/s** | **51.8 tok/s** | Interactive RAG, arbitrary prefix edits (stateless KV slices at any token), and high-throughput JSON/chat on 24–36 GB+ Macs. |
| **Inkling 2 Mini** (`Q8_0`, 24L → 48-slot looped MoE) | `--attn flash` | **150 tok/s** (`90.1 s`) | **0.68–0.83 s** (`13,468` cached) | **17.0–19.4 tok/s** | **16.3 tok/s** | Deep multi-pass looped reasoning per parameter and repeated queries over a cached document (`132×` faster warm TTFT; `3.8×` faster cold 10-K wall time than `llama.cpp`). |

**Practical rules of thumb when running `rustmlx serve`:**

1. **Always prefer `response_format: {"type": "json_schema", ...}` (or `strict: true` tools) over prompt-only `"please output JSON"`:**
   Structured decoding runs **up to 1.5× faster** than unconstrained prose while guaranteeing 100% schema-valid JSON. `rustmlx` applies grammar bitmasks directly in unified memory with **0 extra GPU dispatches**, caches compiled schemas across turns and slots via a SHA-256 `GrammarCache`, prunes non-competitive Gumbel draws in `0-ULP`, and batches deterministic schema-forced token chains (`": "`, required keys, closing braces) in a single forward pass without evaluating `lm_head` at intermediate forced tokens.
2. **Keep `--mtp=3` (default) on Qwen4 for JSON, tools, code, and normal chat (`temp <= 0.8`); pass `--no-mtp` only for ultra-high-temp prose or LoRA:**
   Qwen4's `blk.40` NextN/MTP head populates its 1-layer KV cache with zero prefill penalty (`430–454 tok/s`), coalesces verification state updates, and delivers **+39% to +67%** faster `0-ULP` lossless decoding (`56.3–64.6 tok/s` vs `38.7–40.6 tok/s`). Switch to `--no-mtp` only when sampling very high-entropy text (`temp >= 1.2`) where speculative acceptance falls, or when serving an `--adapter` LoRA (where MTP auto-disables).
3. **Use `--attn flash` for long context on every model *except* Qwen4 (`qwen4exp`):**
   Use `--attn flash` on Gemma 4, Inkling 2, Qwen2.5/3/3.5, Llama 3/4, Mixtral, and Phi-4 to eliminate `O(T^2)` attention score buffers. On **Qwen4**, leave the default `--attn exact`: Qwen4's lightning-indexer sparse attention (QSA) already restricts attention to a sparse block mask natively (and refuses `--attn flash`).
4. **How to get sub-second (`0.38–0.69 s`) warm TTFT on Stateless vs Hybrid/Recurrent models:**
   - **Stateless KV models (`Gemma 4`, `Qwen2.5/3`, `Llama 3/4`, `Mistral`, `Mixtral`, `Phi-4`):** Zero prompt engineering needed — `RadixPrefixCache` rewinds or imports the exact longest common token prefix across slots at any arbitrary token boundary.
   - **Hybrid / recurrent / looped models (`Qwen4`, `Qwen3.5`, `Inkling 2`):** Because recurrent `GatedDeltaNet`, N-gram PLE conv, and looped states cannot be sliced arbitrarily mid-chunk without a checkpoint, place shared RAG documents, filings, or codebase context in the **`system` message** (or mark the boundary with Anthropic `cache_control: {"type": "ephemeral"}` / OpenAI `cache_prefix_tokens`). `rustmlx serve` automatically snapshots the exact recurrent + MTP state at that boundary (plus multi-turn/retry body anchors and learned common prefixes) so every follow-up query across any slot skips prefill in **`0.38–0.69 s`**.

### Accuracy & determinism vs llama.cpp: AMD 2015-04-16 8-K (~10.9k tokens)

#### Byte-identical prefix & warm-cache determinism
At `temperature = 0.0` (greedy), `llama.cpp` and `rustmlx` produced the **exact same first 199 characters**, agreeing on all 6 closed categorical labels (`6/6` match with `agy-cli`) and identical JSON key order up to `"highlight_count":`, before diverging only on extraction verbosity:

| Engine | After char 200 | Tokens | Chars |
|---|---|---:|---:|
| `llama.cpp` | `3,"highlights":[...]` | 918 | 3,641 |
| `rustmlx` | `5,"highlights":[...]` | 1,741 | 6,283 |

`rustmlx` also verified bit-for-bit internal determinism under non-zero temperature: a warm `temp = 0.3` run importing `10,899` Radix-cached tokens (`48 ms` TTFT) produced **100% byte-identical** output to the earlier cold run.

#### Head-to-head scorecard

| Metric | `agy-cli` | `llama.cpp` (`0.0` / `0.3`) | `rustmlx` (`0.0` / `0.3`) | Notes |
|---|---|---|---|---|
| Prompt tokens | — | 10,913 | 10,900 | `llama.cpp` adds ~13-tok header |
| Cold prefill (~10.9k) | — | 1,238 tok/s (`8.81 s`) | 381 tok/s (`28.6 s`) | `llama.cpp` 3.25× faster |
| Warm TTFT | — | `0.038 s` | `0.048 s` | Both `< 50 ms` |
| Greedy decode (`temp=0.0`) | — | 121 tok/s (`918` out) | 57 tok/s (`1,741` out) | `llama.cpp` 2.14× faster |
| Prod decode (`temp=0.3`) | — | 120 tok/s (`1,060` out) | 41 tok/s (`1,612–1,795` out) | `llama.cpp` 2.9× faster |
| 6 closed ML labels | 6/6 | 6/6 ✅ | 6/6 ✅ | Identical |
| `highlights` / `lowlights` (net) | 3 / 4 | 3 / 4 ✅ | 5 / 4 ⚠ | `llama.cpp` matched `agy-cli` |
| `n_quant_signals` (max 8) | 8 | 0 (omitted) ❌ | 8 ✅ | `llama.cpp` dropped the array |
| `json_object` schema (pass-1) | ok | ok ✅ | `string_too_long` (`346 > 320`) | `rustmlx` ~25 chars over |
| Factual hallucinations | 0 | 0 | 0 | Both fully grounded |
| Covenant / GF spend recall | High | Good | Deepest | `rustmlx` extracted ~75% more detail |

- **Correctness**: Both engines are fully grounded (`0` hallucinations) and match `6/6` on the closed categorical labels.
- **Completeness**: `rustmlx` populated more structured fields (including all 8 `quant_signals`) and extracted deeper covenant detail; `llama.cpp` was more concise and matched the baseline highlight count.
- **Speed**: `llama.cpp` remains faster on raw prefill and decode for this workload, while both engines achieve `< 50 ms` warm TTFT.

---


## CLI subcommands & full parameter reference

Every subcommand runs via the single `rustmlx` binary (full flag tables, Rust API snippets, and recipes in **[docs/CLI_REFERENCE.md](docs/CLI_REFERENCE.md)**):

- **Inference & serving ([§1](docs/CLI_REFERENCE.md#1-inference--long-context-parameters)):** `rustmlx generate`, `rustmlx serve` (OpenAI- & `llama-server`-compatible multi-slot HTTP/SSE daemon), and `rustmlx long-context` (32k–128k+ harness).
- **Adapter & preference training ([§2](docs/CLI_REFERENCE.md#2-fine-tuning-peft-adapters--preference-optimization)):** `rustmlx lora-train` (LoRA, QLoRA, LoRA+, DoRA/QDoRA, IA³, `modules_to_save`), `rustmlx dpo-train` (DPO, SimPO, ORPO), and `rustmlx lora-merge`.
- **Full-parameter SFT ([§3](docs/CLI_REFERENCE.md#3-full-parameter-dense-fine-tuning-rustmlx-full-train)):** `rustmlx full-train` (dense `bf16`/`f16`/`f32` checkpoints with `f32` master weights).
- **Calibration & GGUF quantisation ([§4](docs/CLI_REFERENCE.md#4-importance-matrices--gguf-quantisation-rustmlx-imatrix--rustmlx-quantize)):** `rustmlx imatrix` and `rustmlx quantize` (`llama-quantize`-identical GGUF encoder & HF -> GGUF converter).
- **Evaluation & micro-benchmarks ([§5](docs/CLI_REFERENCE.md#5-perplexity-kl-divergence-evaluation--benchmarks)):** `rustmlx eval-ppl`, `device-info`, `bench-decode`, `bench-prefill`, and `bench-long`.
- **Residual-stream steering ([§6](docs/CLI_REFERENCE.md#6-residual-stream-steering-rustmlx-steer--rustmlxsteer)):** `rustmlx steer` (frozen orthogonal Procrustes alignment).
- **Refusal-direction abliteration ([contract](docs/FP_CONTRACT_ABLITERATE.md)):** `rustmlx abliterate` (`--mode probe|steer|lora|excise|verify`, `--method diff-in-means|trimmed-diff-in-means|pca-svd|whitened-svd|subspace-svd`, `--rank K`, `--auto-select --max-kl 0.08`, `--moe-experts none|all|top-k:K|thresh:T`, `--report-json`).

---

## 7. Runtime, memory pool & profiling API (`rustmlx` & `rustmlx::alloc`)

| API Function / Type | Default / Behaviour | When to use |
|---|---|---|
| `Device::Gpu` / `Device::Cpu`, `array.on(dev)` | Explicit device; zero-copy unified memory | Run on `Device::Gpu`; use `Device::Cpu` for bit-exact reference checks. |
| `rustmlx::verify_fp_contract()` / `device_info()` | Probes FTZ, RNE, FMA, owned `exp`/`log`, caps | Startup hardware cap & FP contract check. |
| `rustmlx::eval(&[&a])` / `eval_with(roots, opts)` | Lazy DAG eval with MSL fusion (`fuse: true`) | Materialise lazy arrays at step boundaries (`fuse: false` for unfused benches). |
| `alloc::set_max_cached_bytes(bytes)` / `clear_cache()` | Idle pool cap `min(4 GiB, RAM / 16)` | Raise on heavy prefills; `clear_cache()` between sequential model loads. |
| `alloc::live_bytes()`, `peak_bytes()`, `reset_peak()` | Page-accurate unified-memory accounting | `reset_peak()` before a loop and `peak_bytes()` after for live high-water marks. |
| `alloc::set_kernel_profile(true)` / `kernel_profile()` | Metal GPU timestamps (`gpu_seconds()`, `dispatches()`) | Profile kernel bottlenecks without Xcode (`(class, count, gpu_secs)`). |
| `fusion_cache_stats()` / `plan_cache_stats()` | Pipeline & execution-plan cache counters | Confirm steady-state steps hit cached plans (`0` recompiles/step). |

---

## Guides & specifications

- [CLI & Rust API reference](docs/CLI_REFERENCE.md) — complete flag tables and code examples for all `rustmlx` commands
- [C11 ABI & Python bindings](docs/capi.md) — `librustmlx_capi`, `include/rustmlx.h`, and zero-dependency Python `ctypes` usage
- [Inference & long context](docs/inference.md) — safetensors & GGUF loading, BERT embeddings, KV cache modes, memory limits
- [LoRA, QLoRA & merging](docs/lora.md) — `bf16` LoRA vs QLoRA, DoRA, LoRA+, IA³, DPO, `lora-merge`, full fine-tuning
- [Unsloth & PEFT interop](docs/unsloth.md) & [PEFT technical reference](docs/LORA_INTEROP.md) — exchanging adapters and merged checkpoints with HF `peft` and Unsloth
- [Mixture of experts](docs/moe.md) — MoE safetensors & GGUF loading, routing, and MoE LoRA / QLoRA
- [Hybrid linear attention](docs/LINEAR_ATTENTION.md) — Qwen3.5 `GatedDeltaNet` recurrence, checkpointing, and LoRA backward
- [Quantising models](docs/quantize-guide.md), [Quantiser research](docs/QUANTIZE.md) & [Safetensors -> GGUF](docs/QUANTIZE_SAFETENSORS.md) — `rustmlx imatrix` and `llama-quantize`-identical GGUF encoding
- [Residual-stream steering](docs/STEER_RESULTS.md) — orthogonal Procrustes alignment experiments, scaling curves, and latency
- [Refusal-direction abliteration](docs/FP_CONTRACT_ABLITERATE.md) — T0 `f64` estimators (`diff-in-means`, `pca-svd`, `whitened-svd`), directional steering, rank-1 LoRA export, and MoE expert-granular surgery
- [Output quality vs llama.cpp](docs/EVAL.md) — perplexity and KL-divergence methodology and measurements
- [The bit-exact contract](docs/contract.md) & [Full FP specification](docs/FP_CONTRACT.md) — T1–T3 floating-point rules and companion contracts
- [Developing rustmlx](docs/developing.md), [Roadmap](docs/ROADMAP.md) & [Next plan](docs/PLAN_NEXT.md) — crate architecture, engineering rules, and benchmarks

---

## Acknowledgments

- Thanks to **Paul H.** for contributing the Apple M4 ([`Apple-M4-Pro__macos-27.0.1-26A434.txt`](docs/fp-baselines/Apple-M4-Pro__macos-27.0.1-26A434.txt)) floating-point contract hardware baseline.
