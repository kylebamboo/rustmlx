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
- **Architectures:** Llama, Qwen2, Qwen3, plus Qwen3-MoE and Qwen2-MoE (see [moe.md](moe.md)), and the
  Qwen3.5 hybrid decoders (`Qwen3_5ForConditionalGeneration`: Qwen3.5-0.8B ... 27B, Qwen3.8-27B; see below).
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

## Qwen3.5 (hybrid linear attention)

Point `generate` (or `LlamaModel::load`) at the Hugging Face directory as downloaded: the text decoder
under `model.language_model.*` is loaded, the vision tower and the multi-token-prediction head are
ignored. Three of every four layers are Gated DeltaNet (linear attention with a recurrent state), the
fourth a gated softmax attention with partial RoPE. The cache keeps, per linear layer, a fixed-size
state (the conv window and a [heads, 128, 128] f32 matrix), so memory does not grow with context there.

- GPU and `--cpu` give identical bits; a prompt fed in one call, in pieces or token by token gives
  identical logits and states (docs/FP_CONTRACT.md, "Linear attention").
- Prefill runs the exact recurrence token by token (no chunked approximation of the sum order); it is
  parallel over heads and state columns.
- Not supported: the MoE variants (Qwen3.5-A3B/A17B, Qwen3-Next), Qwen3.5 GGUF files, LoRA adapters on
  hybrid models. These are refused with a clear error.
- Speed and agreement with Hugging Face transformers: ROADMAP, "Hybrid linear attention". Dense bf16
  decode is slow (9B: 5.3 tok/s) because dense matmuls have no matrix-vector schedule yet.

## Speed (M3 Ultra, Qwen3-VL-4B 4-bit unless noted)

| | |
|---|---|
| Decode | about 64 tok/s at short context (50 before the qmatvec and scheduling work of December 2026), about 30 tok/s at 8k |
| Prefill | about 200 tok/s for 20 tokens, about 1000 tok/s at 2k, an 8k prompt in about 10 s |
| GGUF Qwen3 0.6B (Q8_0 / Q4_K_M) | about 145 / 140 tok/s decode at short context, 85 / 83 at 2k, 51 / 50 at 8k; about 3400 / 3350 tok/s prefill at 512 tokens (measured on a shared GPU, where the previous build ran 70 / 73 decode and 1340 / 1215 prefill). That is 0.5-0.65x llama.cpp's exact-attention (fa 0) speed on the same files: see ROADMAP, "Performance analysis" |
| Qwen3-VL-30B-A3B MoE 4-bit | about 53 tok/s decode, 665-740 tok/s prefill |
| Qwen3.5-0.8B / 9B bf16 (hybrid) | 25.8 / 5.3 tok/s decode, 3750 / 496 tok/s prefill at 512 tokens |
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
