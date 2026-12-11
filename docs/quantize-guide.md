# Quantising models

rustmlx writes GGUF files that llama.cpp (and rustmlx) load: Q8_0, Q6_K, Q4_K, the Q4_K_M mix, and
plain F16/BF16/F32 conversions of Hugging Face checkpoints. On the models measured, the output is
byte-identical to `convert_hf_to_gguf.py` and `llama-quantize` (docs/QUANTIZE_MEASUREMENTS.md has the
evidence, docs/QUANTIZE.md the exact rules).

```
cargo run --release -p rustmlx --example quantize -- --type TYPE --input IN --output OUT.gguf [options]
```

## From a GGUF file

The input's matrices must be F32, F16 or BF16 (an already-quantised tensor is refused):

```
quantize --type q4_k_m --input model-f16.gguf --output model-Q4_K_M.gguf
```

| `--type` | Result | llama-quantize equivalent |
|---|---|---|
| `q4_k_m` (or `q4_k`) | Q4_K, with Q6_K for the output embedding and some attn_v/ffn_down layers (Q5_K attn_v on 70B models) | `Q4_K_M` |
| `q4_k_pure` | every matrix Q4_K | `--pure Q4_K_M` |
| `q6_k` | every matrix Q6_K | `Q6_K` |
| `q8_0` | every matrix Q8_0 | `Q8_0` |

Norms and other 1-D tensors are copied. A matrix whose rows are not a multiple of 256 falls back
as llama.cpp does (Q4_K to Q5_0, Q6_K to Q8_0, else F16). `q4_k_m` knows the llama, qwen2 and
qwen3 dense layouts; the uniform types work for any architecture.

## From a Hugging Face directory

Dense `LlamaForCausalLM`, `Qwen2ForCausalLM` and `Qwen3ForCausalLM` checkpoints with F16/BF16/F32
safetensors and a `tokenizer.json`:

```
quantize --type f16 --input ./Qwen3-0.6B --output qwen3-0.6b-f16.gguf      # convert only
quantize --type q4_k_m --input ./Qwen3-0.6B --output qwen3-0.6b-Q4_K_M.gguf  # convert and quantise
```

`f16`, `bf16` and `f32` only convert (like `convert_hf_to_gguf.py --outtype`). A quantised type
converts losslessly to a temporary file next to the output, then quantises it. The name keys
(`general.name`, `basename`, `finetune`, `version`, `size_label`, and the license, tags, languages
and base models of a `README.md` model card) are derived as `convert_hf_to_gguf.py` derives them,
from the model card, `_name_or_path` in `config.json` and the directory name; `--name NAME`
overrides `general.name`. A model card whose relevant keys use YAML we do not read (block scalars,
nested mappings) is refused; remove those keys or the card. Unsupported inputs (other architectures, MoE, RoPE
scaling, sentencepiece tokenizers, MLX-quantised checkpoints, ...) are refused with a message.

The tokenizer's pre-tokenizer is recognised by llama.cpp's fingerprint (Llama 3 and the Qwen family).
For a tokenizer it does not recognise, `--pre llama-bpe` or `--pre qwen2` names it explicitly, if
you know which one it is.

## With an importance matrix

An imatrix weights each column of a matrix by how large its inputs are on calibration text,
which usually improves low-bit quality. Make one with llama.cpp, then pass it:

```
llama-imatrix -m model-f16.gguf -f calibration.txt -o imatrix.gguf
quantize --type q4_k_m --input model-f16.gguf --output model-Q4_K_M.gguf --imatrix imatrix.gguf
```

Both the GGUF imatrix and the legacy `.dat` format are read. The output records the imatrix's file
name, dataset and counts in `quantize.imatrix.*`, as `llama-quantize` does. Q8_0 ignores the
imatrix.

## Loading the result

```
cargo run --release -p rustmlx --example generate -- model-Q4_K_M.gguf "The capital of France is"
```

See [inference.md](inference.md). The same file runs in llama.cpp (`llama-cli`, `llama-simple`).

## Notes

- The output depends only on the input, the type and the imatrix. The thread count (`--threads N`)
  does not change it.
- The encoder is a scalar reference implementation: 4-20x slower than `llama-quantize`
  (seconds for a 0.6B model, minutes for 8B). Quantising is a one-off offline step, so speeding it
  up is deferred.
- Split GGUF inputs, `--tensor-type` overrides and other mixes (Q5_K_M, Q3_K_M, ...) are not
  supported.
