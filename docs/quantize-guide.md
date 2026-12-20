# Quantising models

rustmlx writes GGUF files that llama.cpp (and rustmlx) load: the K-quant mixes (Q2_K..Q5_K_M/S/L),
IQ4_NL/IQ4_XS, Q8_0, Q6_K, the legacy Q4_0/Q4_1/Q5_0/Q5_1, MXFP4_MOE, pure single-type variants, and
plain F16/BF16/F32 conversions of Hugging Face checkpoints. The full `--type` list and the per-tensor
override flags are in [CLI_QUANTIZE.md](CLI_QUANTIZE.md) §1.2; this guide walks through the common ones. On the models measured, the output is
byte-identical to `convert_hf_to_gguf.py` and `llama-quantize` (pinned: Homebrew llama.cpp 1.2.0, ggml
1.3.0, whose 4-dimension tensor headers we write too; docs/QUANTIZE_MEASUREMENTS.md has the evidence,
docs/QUANTIZE.md the exact rules).

```
rustmlx quantize --type TYPE --input IN --output OUT.gguf [options]
```

(`rustmlx` is the unified binary from `cargo install --path crates/rustmlx`; without installing it,
`cargo run --release -p rustmlx -- quantize ...` runs the same code. `rustmlx quantize --help` lists
every option.)

## From a GGUF file

The input's matrices must be F32, F16 or BF16 (an already-quantised tensor is refused):

```
rustmlx quantize --type q4_k_m --input model-f16.gguf --output model-Q4_K_M.gguf
```

| `--type` | Result | llama-quantize equivalent |
|---|---|---|
| `q4_k_m` (or `q4_k`) | Q4_K, with Q6_K for the output embedding and some attn_v/ffn_down layers (Q5_K attn_v on 70B models) | `Q4_K_M` |
| `q4_k_pure` | every matrix Q4_K | `--pure Q4_K_M` |
| `q6_k` | every matrix Q6_K | `Q6_K` |
| `q8_0` | every matrix Q8_0 | `Q8_0` |
| `q5_k_m` / `q5_k_s`, `q4_k_s`, `q3_k_l` / `q3_k_m` / `q3_k_s`, `q2_k`, `q2_k_s` | the K-quant mixes of the same name (`q2_k_s` needs `--imatrix`, as in `llama-quantize`) | same name |
| `iq4_xs`, `iq4_nl` (and `*_pure`) | IQ4 non-linear 4-bit mixes | `IQ4_XS`, `IQ4_NL` |
| `q5_1`, `q5_0`, `q4_1`, `q4_0` | legacy 32-value block types | same name |
| `mxfp4_moe` | 3-D MoE expert tensors MXFP4, the rest Q8_0 | `MXFP4_MOE` |

The rows above are the common choices; the full list with the bits-per-weight guidance is in
CLI_QUANTIZE §1.2.

Norms and other 1-D tensors are copied. A matrix whose rows are not a multiple of 256 falls back
as llama.cpp does (Q4_K to Q5_0, Q6_K to Q8_0, else F16). The mixes (`q4_k_m` and the other
K-quant mixes) know 17 architectures (CLI_QUANTIZE §1.2); the uniform types work for any architecture.

## From a Hugging Face directory

`LlamaForCausalLM`, `Qwen2ForCausalLM` (including DeepSeek-R1-Distill-Qwen),
`Qwen3ForCausalLM`, `Qwen2MoeForCausalLM` and `Qwen3MoeForCausalLM` (2-D `experts.{0..E}` or
transformers v5 fused 3-D `experts.gate_up_proj`), and Qwen3.5 (`Qwen3_5[Moe]ForCausalLM` /
`ForConditionalGeneration`) checkpoints with F16/BF16/F32 safetensors and a byte-level BPE
`tokenizer.json`. No other `architectures` value is converted:

```
rustmlx quantize --type f16 --input ./Qwen3-0.6B --output qwen3-0.6b-f16.gguf      # convert only
rustmlx quantize --type q4_k_m --input ./Qwen3-0.6B --output qwen3-0.6b-Q4_K_M.gguf  # convert and quantise
```

`f16`, `bf16` and `f32` only convert (like `convert_hf_to_gguf.py --outtype`). A quantised type
quantises the lossless conversion as it reads it, one tensor at a time, without writing an
intermediate file; the output is the same bytes as converting first and quantising that. The name keys
(`general.name`, `basename`, `finetune`, `version`, `size_label`, and the license, tags, languages
and base models of a `README.md` model card) are derived as `convert_hf_to_gguf.py` derives them,
from the model card, `_name_or_path` in `config.json` and the directory name; `--name NAME`
overrides `general.name`. A model card whose relevant keys use YAML we do not read (block scalars,
nested mappings) is refused; remove those keys or the card. Everything else is refused with a
message: other architectures (e.g. Mistral, Mixtral, Phi-4 or Gemma, even where rustmlx loads them
for inference), any `rope_scaling` / `rope_parameters` other than `rope_type: "default"` or, on Llama, `"llama3"`
(Llama 3.1+; we write the reference's generated `rope_freqs` tensor, byte-identical), sentencepiece tokenizers, MLX-quantised checkpoints, and unknown tensors.

The tokenizer's pre-tokenizer is recognised by llama.cpp's fingerprint (Llama 3 `llama-bpe`, the
Qwen2/Qwen3 `qwen2` family, Qwen3.5 `qwen35` and DeepSeek-R1-Distill-Qwen `deepseek-r1-qwen`). For a
tokenizer that is not recognised, `--pre llama-bpe|qwen2|qwen35|deepseek-r1-qwen|pixtral` names it explicitly, if you know which
one it is.

## With an importance matrix

An imatrix weights each column of a matrix by how large its inputs are on calibration text,
which usually improves low-bit quality. Collect one with `rustmlx imatrix` on the model you are
about to quantise (an HF directory or a float GGUF), then pass it:

```
rustmlx imatrix -f calibration.txt -o imatrix.gguf --chunks 100 ./Qwen3-0.6B
rustmlx quantize --type q4_k_m --input ./Qwen3-0.6B --output qwen3-0.6b-Q4_K_M.gguf --imatrix imatrix.gguf
```

`rustmlx imatrix` records `Σx²` per input column of every `blk.*` matrix (MoE experts get 3-D
per-expert entries), GPU and CPU bit-identical ([FP_CONTRACT_IMATRIX.md](FP_CONTRACT_IMATRIX.md),
flags in CLI_QUANTIZE §1.1). It refuses Qwen4, Inkling 2, Muse-Glimmer and Gemma 4 models. Its
statistic is `llama-imatrix`'s, but the activations come from rustmlx's forward pass, so the values
differ slightly from llama.cpp's. An imatrix from `llama-imatrix` works too.

Both the GGUF imatrix and the legacy `.dat` format are read (write `.gguf` for MoE models). The output records the imatrix's file
name, dataset and counts in `quantize.imatrix.*`, as `llama-quantize` does. Q8_0 and MXFP4 ignore
the imatrix.

## Loading the result

```
rustmlx generate model-Q4_K_M.gguf "The capital of France is"
```

See [inference.md](inference.md). The same file runs in llama.cpp (`llama-cli`, `llama-simple`).

## Notes

- The output depends only on the input, the type, the imatrix and the per-tensor overrides. The
  thread count (`--threads N`) does not change it.
- A Hugging Face input is converted tensor by tensor while it is quantised, so it needs free disk
  space only for the output (earlier versions wrote a full-precision temporary copy first: 18 GB
  more for Qwen3.5-9B). Memory peaks with the largest tensor (about 12 bytes per value of it,
  e.g. 12.5 GB for Qwen3.5-9B's 1.0 G-value embedding), not with the model size; file pages are
  dropped from the resident set once read.
- The per-row encoder is a scalar implementation, about 1.2-1.4x slower than `llama-quantize` on all
  cores (seconds for a 0.6B model; docs/QUANTIZE_MEASUREMENTS.md, Speed). Rows are already split across threads
  (`--threads N`, default all cores; the output is byte-identical for any thread count); making
  the per-row encoder itself faster is optional polish, as quantising is a one-off offline step.
- `--tensor-type NAME=TYPE` (repeatable, or `--tensor-type-file`), `--leave-output-tensor`,
  `--output-tensor-type` and `--token-embedding-type` work as in `llama-quantize`
  (CLI_QUANTIZE §1.2). Split GGUF outputs (`--keep-split`) are not supported.
