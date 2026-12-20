# `rustmlx imatrix` & `rustmlx quantize` reference

Moved out of [CLI_REFERENCE.md](CLI_REFERENCE.md) §4 to keep each doc under the size cap.

## 1. Importance matrices & GGUF quantisation (`rustmlx imatrix` & `rustmlx quantize`)

### 1.1 `rustmlx imatrix` — native calibration collector

Before quantising to 3–4 bits (`q3_k_m`, `q4_k_m`, `q4_0`), run `rustmlx imatrix` on 50–200 chunks of representative domain text. Records per-channel activation energy (`Σx²`, incl. **3-D per-expert stats** on MoE and tiled value-head channels on Qwen3.5) so `rustmlx quantize --imatrix` protects outlier weights (`GPU == CPU` 0-ULP, [contract](FP_CONTRACT_IMATRIX.md)).

```sh
rustmlx imatrix -f calib.txt -o imatrix.gguf --chunks 100 ./merged-model
```

| Parameter | Default | Accepted Values | Rust API Equivalent | Guidance |
|---|---|---|---|---|
| `<model-dir-or.gguf>` | *(required)* | Supported dir or `.gguf` | `LlamaModel` in `collect_imatrix` | Calibrate on the dense `bf16`/`f16` model (or float `.gguf`) you are about to quantise. |
| `-f`, `--file`, `--data` | *(required)* | UTF-8 text file | Tokenised `tokens: &[u32]` | Match target domain (e.g. prose + code); requires at least `--chunk` tokens. |
| `-o`, `--out`, `--output` | *(required)* | `.gguf` *(default)* or `.dat` | `to_gguf_bytes` / `to_legacy_bytes` | **Always use `.gguf`** (required for 3-D MoE imatrix; read by `rustmlx quantize` and `llama-quantize`). |
| `-c`, `--chunk`, `--ctx-size` | `512` | `usize >= 1` | `CollectOptions.chunk_size` | Tokens per independent forward chunk (`512` matches `llama-imatrix`). |
| `--chunks` | All full chunks | `usize >= 1` | `CollectOptions.max_chunks` | **`64–200` chunks** (`32k–100k` tokens) saturate channel importance rankings. |
| `--process-output` | Off | Flag | `CollectOptions.process_output` | Also records `output.weight` / tied `token_embd.weight` activations (helpful for `q3_k_*`). |
| `--no-add-special` | Off (prepends BOS) | Flag | `tok.encode(&text, false)` | Skip leading BOS if your corpus already embeds document delimiters. |
| `--f32-residual` / `--adapter` / `--cpu` | Off / `None` / `Gpu` | Same as `generate` | `GgufLoadOptions` / `LoraAdapter` / `Device::Cpu` | Optional `f32` GGUF residual, unmerged LoRA calibration, or byte-identical CPU check. |

### 1.2 `rustmlx quantize` — HF -> GGUF conversion & `llama-quantize`-identical quantiser

The reference is Homebrew `llama-quantize` 1.2.0 (build 13368, `7b923e60a`, ggml 1.3.0). As it does, the quantiser writes every tensor info with 4 dimensions padded with 1s ([QUANTIZE.md](QUANTIZE.md)).

`rustmlx quantize` converts HF safetensors directories — dense (`LlamaForCausalLM`, `Qwen2`, `DeepSeek-R1-Distill-Qwen`, `Qwen3`), sparse MoE (`Qwen2Moe`, `Qwen3Moe`, 2-D `experts.{0..E}` & v5 3-D `experts.gate_up_proj`), and Qwen3.5 hybrids (`Qwen3_5` & `Qwen3_5Moe`) — to GGUF (any other `architectures[0]`, including `MistralForCausalLM`, `MixtralForCausalLM`, `Phi3ForCausalLM` and Gemma, is refused — convert those with another tool and quantise the float GGUF; `rope_scaling` / `rope_parameters` other than `rope_type: "default"` (or `llama3` on Llama 3.1+, written with the reference's `rope_freqs` tensor), sentencepiece tokenizers and quantised checkpoints are refused too; [QUANTIZE_SAFETENSORS.md](QUANTIZE_SAFETENSORS.md)) and encodes block-quantised GGUFs **whole-file byte-identical** to `llama-quantize` ([contract](FP_CONTRACT_GGUF_QUANT_EXT.md)).

```sh
rustmlx quantize --type q4_k_m --imatrix imatrix.gguf --input ./merged-model --output ./merged-q4_k_m.gguf
```

| Parameter | Default | Accepted Values | Rust API Equivalent | Guidance |
|---|---|---|---|---|
| `--type` | *(required)* | **Mixes:** `q4_k_m` (`q4_k`), `q5_k_m` (`q5_k`), `q3_k_m` (`q3_k`), `q2_k` (`q2_k_m`), `q2_k_s` *(needs `--imatrix`)*, `q6_k`, `q8_0`<br>**Non-linear IQ:** `iq4_xs`, `iq4_nl`<br>**Lighter/pure:** `q4_k_s`, `q3_k_l`, `q5_k_s`, `q3_k_s`, `q5_k_pure`, `q4_k_pure`, `q3_k_pure`, `q2_k_pure`, `iq4_xs_pure`, `iq4_nl_pure`<br>**Legacy:** `q5_1`, `q5_0`, `q4_1`, `q4_0`<br>**MoE:** `mxfp4_moe` (3-D experts MXFP4, rest Q8_0)<br>**Float:** `bf16`, `f16`, `f32` | `QuantType` / `ConvertOptions.outtype` | **`q4_k_m`** (`~4.8 bpw`) / **`iq4_xs`** (`~4.25 bpw`): everyday sweet spot.<br>**`q5_k_m`** (`~5.7 bpw`): coding, math & reasoning.<br>**`q6_k`** / **`q8_0`**: near-lossless / QLoRA base.<br>**`q3_k_m`** (`~3.9 bpw`) / **`q2_k`** (`~3.3 bpw`) / **`q2_k_s`** (`~2.6 bpw`, **requires `--imatrix`**): tight RAM.<br>**`bf16`/`f16`/`f32`**: lossless HF -> float GGUF. |
| `--input` | *(required)* | Float `.gguf` or HF dir | `quantize_gguf` / `quantize(&HfSource)` / `convert_hf_dir` | Float (`F32`/`F16`/`BF16`) `.gguf` or HF safetensors dir. A quantised `--type` quantises the dir's lossless conversion tensor by tensor as it reads the shards: no intermediate file, so the only extra disk is the output (bytes identical to converting first). |
| `--output` | *(required)* | Output `.gguf` path | Output file | Checked before any model is read: refuses a directory, a trailing `/`, a missing directory, a file you may not write, or an input file. Each run writes its own hidden `.rxq-*.partial` beside the file (or a symlink's target), with the output's permissions from creation, and renames it over the output when complete: on error or Ctrl-C / SIGTERM (stops between tensors, then exits by that signal; an inherited ignore is kept) the existing output is kept and the partial removed; concurrent runs never mix (the last to finish wins). Library callers cancel with `gguf_write::request_interrupt()`: a request made before `quantize` / `convert_hf_dir` is called stops that run at its first tensor (`Error::Interrupted`), and the last overlapping run to end (success, error or stop) clears a programmatic request, so it stops every run in progress and never a later one; a signal is never cleared (`ConvertOptions.on_tensor` is called before each tensor read). Only a hard kill (SIGKILL, a second Ctrl-C, a crash) leaves a partial: delete it by hand (the next run lists any it finds). The check that the partial was not swapped is best-effort: do not write into a directory untrusted users can write without the sticky bit. |
| `--imatrix` | `None` | `.gguf` or `.dat` imatrix | `QuantizeOptions.imatrix` | Strongly recommended for **`q3_k_*` and `q4_k_*`** (incl. 3-D MoE per-expert importance weights). |
| `--name` | Auto-derived | String | `ConvertOptions.name` | Overrides `general.name` on HF dir inputs (pass explicitly for `--input .`). |
| `--pre` | Auto-fingerprinted | `llama-bpe`, `qwen2`, `qwen35`, `deepseek-r1-qwen`, `pixtral` | `ConvertOptions.pre_tokenizer` | Needed only when the tokenizer's fingerprint is not recognised, for example after a fine-tune modified `tokenizer.json`'s pre-tokenizer. DeepSeek-R1-Distill-Qwen is recognised as `deepseek-r1-qwen` (its `LlamaTokenizerFast` bos is included in the fingerprint, as in transformers). |
| `--threads` | All CPU cores | `usize >= 1` | `QuantizeOptions.threads` | Parallel host encoder threads; output bytes are 100% invariant to `--threads`. |
| `--tensor-type` / `--tensor-type-file` | None | `REGEX=TYPE` (repeatable) / whitespace-separated file of them | `PlanOverrides::push_tensor_type` | As `llama-quantize`: the first pattern (regex search, pattern lower-cased) whose type differs from the base type replaces the mix rule for that tensor, e.g. `--tensor-type attn_v=q8_0`; an override does not advance the mixes' `attn_v` / `ffn_down` counters. `TYPE` must have an encoder: `q8_0`, `q4_0`, `q4_1`, `q5_0`, `q5_1`, `q2_k`..`q6_k`, `iq4_nl`, `iq4_xs`, `mxfp4`, `f16`, `bf16`, `f32`. |
| `--leave-output-tensor`, `--output-tensor-type`, `--token-embedding-type` | Off | flag / ggml type | `PlanOverrides` | Keep `output.weight` unchanged, or force the output / token-embedding type. On a tied-embedding model (no `output.weight`), `--output-tensor-type` sets `token_embd.weight` as the reference does: after `--token-embedding-type` and a matching `--tensor-type`, not for pure types. |

*(The K-quant mixes `q2_k`, `q2_k_s`, `q3_k_s`/`m`/`l`, `q4_k_s`/`m`, `q5_k_s`/`m`, `iq4_nl` and `iq4_xs` apply the reference's per-tensor rules for `general.architecture` `llama`, `llama4`, `qwen2`, `qwen3`, `qwen2moe`, `qwen3moe`, `qwen35`, `qwen35moe`, `qwen4exp`, `gemma4`, `phi3`, `deepseek2`, `kimi_k2`, `mistral4`, `glm4_moe_lite`, `glm_moe_dsa`, `gpt-oss`, `mistral3` and refuse other architectures; `*_pure`, `q6_k`, `q8_0`, the legacy types and `mxfp4_moe` work on any. GGUF inputs must be `F32`/`F16`/`BF16`; `--type f16|bf16|f32` only converts an HF directory.)*

*(In Rust, `rustmlx::quantize(&weight_2d, group_size, bits)` also encodes in-memory MLX affine 4/8-bit `(wq, scales, biases)` tensors for `group_size` in `{32, 64, 128}`.)*
