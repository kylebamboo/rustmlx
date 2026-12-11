# Inference

## Loading a model

- **Model directory** (Hugging Face / MLX layout): `config.json`, `tokenizer.json`, `*.safetensors`.
  Weights may be dense (f32/f16/bf16) or MLX affine-quantised (4/8-bit).
  `LlamaModel::load(dir, Device::Gpu)`; `Tokenizer::from_file(dir.join("tokenizer.json"))`.
- **GGUF file:** `let g = rustmlx::gguf::Gguf::open(path, Device::Gpu)?`, then `g.load_model()` and
  `Tokenizer::from_gguf(&g)`. Supported tensor types: F32, F16, BF16, Q8_0, Q6_K, Q5_K, Q4_K, Q3_K,
  Q2_K, Q5_0, Q5_1, Q4_0, Q4_1, IQ4_NL, IQ4_XS, so standard `_K_M`, `_K_S` and legacy files load. Each
  dequantises bit for bit as llama.cpp does. A file with any other type (IQ1/IQ2/IQ3, TQ, MXFP4) is
  refused at load with an error naming the tensor and its type.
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
| Decode | about 64 tok/s at short context (50 before the qmatvec and scheduling work of December 2026), about 30 tok/s at 8k |
| Prefill | about 200 tok/s for 20 tokens, about 1000 tok/s at 2k, an 8k prompt in about 10 s |
| GGUF Qwen3 0.6B (Q8_0 / Q4_K_M) | about 145 / 140 tok/s decode at short context, 85 / 83 at 2k, 51 / 50 at 8k; about 3400 / 3350 tok/s prefill at 512 tokens (measured on a shared GPU, where the previous build ran 70 / 73 decode and 1340 / 1215 prefill). That is 0.5-0.65x llama.cpp's exact-attention (fa 0) speed on the same files: see ROADMAP, "Performance analysis" |
| Qwen3-VL-30B-A3B MoE 4-bit | about 53 tok/s decode, 665-740 tok/s prefill |

`examples/bench_decode.rs` and `bench_prefill.rs` measure these on your machine.

## Memory

- Weights are memory-mapped where alignment allows. MLX files with unpadded headers get one aligned
  copy at load.
- Freed GPU buffers are kept for reuse up to a cap: `min(4 GiB, RAM / 16)` by default (3 GiB on a
  48 GB machine, 4 GiB from 64 GB up). `rustmlx::device_info()` reports physical memory and the cap
  in effect, and `rustmlx::alloc::set_max_cached_bytes(bytes)` overrides it (lowering it frees memory
  at once). The `device_info` example prints all of this.

## Troubleshooting

- **"GGUF tensor ... is IQ2_XXS: supported quantised types are ..."**: the file uses a quantisation
  type rustmlx does not read yet. Re-quantise with a supported type, e.g. with `examples/quantize.rs`
  or `llama-quantize ... Q4_K_M`, or see ROADMAP for the remaining gaps.
- **The first run is slow, later runs are fast:** the first use of each fused-kernel pattern compiles
  it, and Metal caches compiled shaders on disk. The first run after an upgrade pays this again.
- **Output differs from llama.cpp:** compare with the same input ids. Use `--raw --add-special`
  against `llama-simple`, because some GGUF files ask for an EOS token to be appended. Remaining
  differences at near-tied logits come from llama.cpp's own arithmetic (e.g. int8 activations); our
  results are defined by [the contract](contract.md).
- **An unsupported RoPE scaling or architecture** is refused at load with a clear error, never run
  approximately.
