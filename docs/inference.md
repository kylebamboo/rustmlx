# Inference

## Loading a model

- **Model directory** (Hugging Face / MLX layout): `config.json`, `tokenizer.json`, `*.safetensors`.
  Weights may be dense (f32/f16/bf16) or MLX affine-quantised (4/8-bit).
  `LlamaModel::load(dir, Device::Gpu)`; `Tokenizer::from_file(dir.join("tokenizer.json"))`.
- **GGUF file:** `let g = rustmlx::gguf::Gguf::open(path, Device::Gpu)?`, then `g.load_model()` and
  `Tokenizer::from_gguf(&g)`. Supported tensor types: F32, F16, BF16, Q8_0, Q4_K, Q6_K. Standard
  Q4_K_M files load. A file with any other type is refused at load with an error naming the tensor and
  its type.
- **Architectures:** Llama, Qwen2, Qwen3, plus Qwen3-MoE and Qwen2-MoE (see [moe.md](moe.md)).
- `Device::Gpu` and `Device::Cpu` give identical logits bit for bit. The CPU stream is the exact
  reference and is much slower; use the GPU for real work.

## Generating text

The `generate` example is the quickest way in:

```sh
cargo run --release -p rustmlx --example generate -- <model-dir-or.gguf> "<prompt>" [max-tokens]
```

| Flag | Effect |
|---|---|
| (default) | greedy decoding; the prompt is wrapped in the model's chat format (ChatML for Qwen, header tokens for Llama 3) |
| `--raw` | feed the prompt as is, without the chat wrapper |
| `--add-special` | with `--raw`: apply the tokenizer's BOS/EOS rules, as llama.cpp's `llama-simple` does (needed to compare with it on files that set `add_eos_token`) |
| `--temperature T --top-k K --top-p P --seed N` | seeded sampling; the same seed gives the same text on every run and on `--cpu` |
| `--adapter DIR` | apply a LoRA adapter saved in PEFT's layout (see [lora.md](lora.md)) |
| `--cpu` | run on the CPU reference stream |

In code, `LlamaModel::generate_greedy(prompt, max_new, stop, on_token)` and
`generate_sampled(prompt, max_new, stop, &SamplingParams { temperature, top_k, top_p }, Key::new(seed), on_token)`
(`rustmlx::random`).

## Speed (M3 Ultra, Qwen3-VL-4B 4-bit unless noted)

| | |
|---|---|
| Decode | about 50 tok/s at short context, about 30 tok/s at 8k |
| Prefill | about 200 tok/s for 20 tokens, about 1000 tok/s at 2k, an 8k prompt in about 10 s |
| GGUF Qwen3 0.6B (Q8_0 / Q4_K_M) | about 90 tok/s decode |
| Qwen3-VL-30B-A3B MoE 4-bit | about 41 tok/s decode, 665-740 tok/s prefill |

`examples/bench_decode.rs` and `bench_prefill.rs` measure these on your machine.

## Memory

- Weights are memory-mapped where alignment allows. MLX files with unpadded headers get one aligned
  copy at load.
- Freed GPU buffers are kept for reuse up to a cap: `min(4 GiB, RAM / 16)` by default (3 GiB on a
  48 GB machine, 4 GiB from 64 GB up). `rustmlx::device_info()` reports physical memory and the cap
  in effect, and `rustmlx::alloc::set_max_cached_bytes(bytes)` overrides it (lowering it frees memory
  at once). The `device_info` example prints all of this.

## Long context

The KV cache has a default mode and opt-in modes. **Every opt-in mode is a different model**: its
logits are not the full model's, and its distance from it is measured (below), never assumed. Each
mode is exact on its own terms: GPU and CPU give identical bits, and so do chunked and one-shot
prefill. The definitions are in [FP_CONTRACT.md](FP_CONTRACT.md) "KV cache modes".

| Flag (`generate`) | API (`KvCacheConfig`) | Effect |
|---|---|---|
| (default) | `KvCacheConfig::default()` | full cache: every position visible; buffers double from 256 rows up to 32768, then grow by 32768 |
| `--kv-window N` | `window: Some(N)` | sliding window: position p sees keys with `p - j < N`; keys keep their original RoPE positions; memory bounded by `S + N + chunk` rows per layer, evicted rows reused as a ring |
| `--kv-sinks S` | `sinks: S` | with a window: the first S positions stay visible forever (attention sinks) |
| `--kv-quant q8` | `quant: Some(KvQuant::Q8)` | keys and values stored 8-bit (MLX affine, groups of 64 per (token, head) row): 53% of the bf16 bytes; attention is defined over the dequantised cache. `q4` exists as an experiment only |
| `--prefill-chunk N` | `prefill_chunk: Some(N)` | feed long prompts N tokens per step (bounded activation memory); window mode defaults to 512 |

```rust
use rustmlx::kvcache::{KvCacheConfig, KvQuant};
let cfg = KvCacheConfig { window: Some(32768), sinks: 4, quant: Some(KvQuant::Q8), ..Default::default() };
let mut cache = model.new_cache_with(cfg)?;
let out = model.generate_sampled_in(&mut cache, &ids, 256, &stop, &params, key, |_| {})?;
let est = model.kv_estimate(ids.len() + 256, &cfg); // bytes/token, rows, bytes
```

Before generating, `generate` estimates the KV memory for the prompt plus max-tokens
(`kvcache::estimate`) and refuses a context whose KV plus weights exceed 90% of Metal's recommended
working set (or of physical memory, if smaller; `kvcache::check_memory`).

**KV bytes per token** (K + V, all layers; one stored row per token and KV head):

| Model | layers x KV heads x head_dim | bf16 | q8 | 32k context, bf16 / q8 | 128k context, bf16 / q8 |
|---|---|---|---|---|---|
| Qwen3-VL-4B | 36 x 8 x 128 | 147,456 B (144 KiB) | 78,336 B (76.5 KiB) | 4.8 / 2.6 GB | 19.3 / 10.3 GB |
| Qwen3-VL-30B-A3B (MoE) | 48 x 4 x 128 | 98,304 B (96 KiB) | 52,224 B (51 KiB) | 3.2 / 1.7 GB | 12.9 / 6.8 GB |

A window of W tokens with S sinks caps this at `S + W + chunk` rows per layer whatever the context:
for the 4B model with W = 32768, S = 4, chunk 512, 4.9 GB (bf16) or 2.6 GB (q8).

**Measured** (M3 Ultra, 4B model; full table, MoE numbers and method in
[ROADMAP.md](ROADMAP.md) "Long context"; `examples/bench_long.rs`, `kv_quality.rs`):

| Context | full | q8 | window 32k + 4 sinks |
|---|---|---|---|
| 8k | 29.7 tok/s decode, 2.4 GB KV | 25.0 tok/s, 1.3 GB | 29.3 tok/s, 2.4 GB |
| 32k | 13.3 tok/s, 9.7 GB | 10.5 tok/s, 5.1 GB | 13.1 tok/s, 4.9 GB |
| 128k | FULL128K_SHORT | 3.1 tok/s, 12.8 GB | 13.2 tok/s, 4.9 GB |

- **q8** halves KV memory but decodes 15-25% slower: decode attention here is bound by its
  sequential P·V chains, not by memory bandwidth, and dequantising lengthens each step. Quality
  against the bf16 cache: mean KL 4e-3 to 1.7e-2 nats per token, top-1 agreement about 97.8%,
  perplexity unchanged, but about 0.5% of positions change by more than 1 nat. Use it when memory is
  the limit. (`q4` is an experiment: perplexity 6.5 → 48.7.)
- **A window** keeps decode speed and memory constant however long the context; keys outside it are
  forgotten (window 1024 + 4 sinks: mean KL 0.15 nats, perplexity 6.48 → 7.14 on a 4k-token text).
- **Chunked prefill** bounds activation memory; it never changes the result. Very long full-mode
  prompts are slow to prefill (128k tokens: about 40 tok/s); window mode prefills 128k at about
  250 tok/s.

## Troubleshooting

- **"GGUF tensor ... is Q5_K: supported quantised types are ..."**: the file uses a quantisation type
  rustmlx does not read yet. Re-quantise with a supported type (e.g. `llama-quantize ... Q4_K_M`), or
  see ROADMAP for the types in progress.
- **The first run is slow, later runs are fast:** the first use of each fused-kernel pattern compiles
  it, and Metal caches compiled shaders on disk. The first run after an upgrade pays this again.
- **Output differs from llama.cpp:** compare with the same input ids. Use `--raw --add-special`
  against `llama-simple`, because some GGUF files ask for an EOS token to be appended. Remaining
  differences at near-tied logits come from llama.cpp's own arithmetic (e.g. int8 activations); our
  results are defined by [the contract](contract.md).
- **An unsupported RoPE scaling or architecture** is refused at load with a clear error, never run
  approximately.
