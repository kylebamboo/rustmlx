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
| `--attn flash` | opt-in flash attention (default `--attn exact`); see below |
| `--cpu` | run on the CPU reference stream |

In code, `LlamaModel::generate_greedy(prompt, max_new, stop, on_token)` and
`generate_sampled(prompt, max_new, stop, &SamplingParams { temperature, top_k, top_p }, Key::new(seed), on_token)`
(`rustmlx::random`).

## Flash attention (opt-in)

`--attn flash` (in code: `model.attn_impl = AttnImpl::Flash`, or `Array::try_flash_attention`
per call) switches attention to an online softmax over fixed blocks of 32 keys and segments of
128 keys, merged in key order. It reads K and V once per GQA group and splits long contexts
over segments, so long-context decode is faster (see the speed table).

What it means:
- It is a **different numerical definition** of attention, pinned in
  [FP_CONTRACT.md](FP_CONTRACT.md), "Flash attention (opt-in)". Results differ from the
  default attention by rounding, so logits differ in the last bits and greedy text can
  diverge after some tokens. In the contract's sense it is a different model.
- It is still exact in its own right: GPU and `--cpu` give identical bits, every run gives
  the same bits, and a cached decode step equals the matching prefill row.
- The default never changes: without the flag, attention is the exact three-stage
  computation, bit for bit as before.
- Training and autodiff use the default attention: a gradient through flash attention
  returns `Error::Unsupported`.

## Speed (M3 Ultra, Qwen3-VL-4B 4-bit unless noted)

| | |
|---|---|
| Decode | about 95 tok/s at short context (65 before the split-K quantised matmuls, 50 before the qmatvec and scheduling work of December 2026), about 30 tok/s at 8k |
| Prefill | about 200 tok/s for 20 tokens, about 1000 tok/s at 2k, an 8k prompt in about 10 s |
| GGUF Qwen3 0.6B (Q8_0 / Q4_K_M) | about 186 / 177 tok/s decode at short context, 136 / 131 at 2k, 69 / 68 at 8k; about 5300 / 5200 tok/s prefill at 512 tokens (on a quiet GPU; the previous build ran 160 / 153 decode and 5650 / 5530 prefill in the same session). That is 0.58-0.66x llama.cpp's exact-attention (fa 0) decode and 0.47x its prefill on the same files: see ROADMAP, "Performance analysis" (split-K round) |
| Qwen3-VL-30B-A3B MoE 4-bit | about 71 tok/s decode (56 before the split-K quantised matmuls), about 650 tok/s prefill at 512 tokens |
| `--attn flash` (opt-in) | decode 1.1x the default at 2k context and 1.4-1.55x at 8k (4B: 24.8 -> 38.5 tok/s at 8k on a busy GPU); same speed at short context; prefill slower than the default. Details: ROADMAP, "Flash attention (opt-in)" |

`examples/bench_decode.rs` and `bench_prefill.rs` measure these on your machine
(`bench_decode ... --attn flash` for the opt-in flash attention; `bench_flash` times one
attention call in each mode, and `flash_quality` compares the two modes' outputs on a model).

## Output quality vs llama.cpp

The `eval_ppl` example computes perplexity and KL divergence exactly as llama.cpp's
`llama-perplexity` does: same chunks and scored tokens, same statistics, and the same
`--kl-divergence-base` file format, so each tool can score the other engine's logits.

```
cargo run --release -p rustmlx --example eval_ppl -- -m model.gguf -f wiki.test.raw --chunks 20
```

Measured on Qwen3-Embedding-0.6B (WikiText-2, `-c 512`, 20 chunks; details and caveats in
[EVAL.md](EVAL.md)):

- On the same weights the two engines' PPL agree to 4 significant digits (995.26 against 995.16
  with F32 weights).
- On the same quantised file, rustmlx is measurably closer to the full-precision output for Q8_0,
  Q4_K_M and Q3_K_M (e.g. Q4_K_M: KLD 0.4082 against 0.4102). The differences are not significant
  for Q6_K, and llama.cpp is slightly closer for Q2_K. llama.cpp's Metal backend rounds activations,
  the KV cache and dequantised weights to half precision; rustmlx keeps them in f32.
- An F16 GGUF runs in f16 activations in rustmlx (MLX semantics), which makes it slightly less
  exact than llama.cpp's F16 run. Use the F32 file, or a quantised one, as the reference.
- The differences between the engines are under 1 % of the error that quantisation itself adds.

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
  differences at near-tied logits come from llama.cpp's own arithmetic (half-precision matmul operands on Metal, int8 activations on its CPU backend; see [EVAL.md](EVAL.md)); our
  results are defined by [the contract](contract.md).
- **An unsupported RoPE scaling or architecture** is refused at load with a clear error, never run
  approximately.
