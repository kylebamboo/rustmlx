# GGUF quantiser: safetensors input

Hugging Face safetensors directories to GGUF, as `convert_hf_to_gguf.py` writes them: the
derivation and the measurements. Part of the quantiser notes in [QUANTIZE.md](QUANTIZE.md); the
commands that reproduce the measurements are in [QUANTIZE_MEASUREMENTS.md](QUANTIZE_MEASUREMENTS.md),
"Reproducing".

## Safetensors input (`convert_hf_to_gguf.py`)

`rustmlx::hf_to_gguf` converts `LlamaForCausalLM`, `Qwen2ForCausalLM` and `Qwen3ForCausalLM`
directories (dense, F16/BF16/F32 safetensors, byte-level BPE `tokenizer.json`) to F32/F16/BF16 GGUF.
It also converts Mistral Small 4 (`Mistral4ForCausalLM`, or `Mistral3ForConditionalGeneration` with a
`mistral4` `text_config`, vision tower dropped) to GGUF `mistral4`: `kv_b_proj` is split into the
absorbed `attn_k_b` / `attn_v_b`, the stacked experts stay fused (`ffn_gate_up_exps`, `ffn_down_exps`),
and `attention.temperature_scale` / `temperature_length` carry the Llama-4 query temperature (the
reference converter omits them). FP8 checkpoints (`quantization_config`) are refused: convert from
a bfloat16 export. The tiny random `tests/fixtures/mistral4_tiny` checks the result against
transformers 5.x (logits agree to f32 round-off). `--pre pixtral` names the tokenizer's pre-tokenizer.
It also converts `Qwen2MoeForCausalLM`, `Qwen3MoeForCausalLM` and Qwen3.5
(`Qwen3_5ForCausalLM`, `Qwen3_5MoeForCausalLM`, and their `ForConditionalGeneration` text configs)
through `hf_to_gguf/hybrid_moe.rs` (2-D, v5 3-D and packed 3-D experts, zero-centred norms,
`A_log`, value-head tiling); this page derives and measures the dense path. Those MoE and
Qwen3.5 directories (including v5 fused float experts) also load directly in `LlamaModel::load`,
and the `tests/quantize_ext` round-trip checks that the converted GGUF gives logits bit-identical
to the directory on CPU and GPU (synthetic checkpoints).
llama.cpp 1579b02 splits the converter into `convert_hf_to_gguf.py` plus `conversion/` (`base.py`,
`llama.py`, `qwen.py`) and `gguf-py/gguf/` (`gguf_writer.py`, `vocab.py`, `metadata.py`,
`utility.py`, `quants.py`, `tensor_mapping.py`). What it does for these architectures, and what we
reproduce:

- **hparams** come from `AutoConfig.from_pretrained(dir).to_dict()` (`base.py` 1857), so
  transformers 4.57's defaults matter: LlamaConfig fills `head_dim` (hidden/heads) and
  `num_key_value_heads` (heads); Qwen2/Qwen3Config default `num_key_value_heads` to 32 and Qwen3's
  `head_dim` to 128. We fill llama's as transformers does and **refuse** a qwen config without
  `num_key_value_heads`, or a Qwen3 config without `head_dim`, rather than guess. Other defaults
  used: `max_position_embeddings` 2048 (llama) / 32768, `rms_norm_eps` 1e-6, `rope_theta` 10000.
- **Metadata order** (`ModelBase.prepare_metadata` `base.py` 1754, `TextModel.set_gguf_parameters`
  2012, `LlamaModel.set_gguf_parameters` `llama.py` 165): `general.architecture`, `general.type =
  "model"`, `general.sampling.*` from `generation_config.json` (top_k and penalty_last_n i32, the
  rest f32), `general.name`, [`general.basename`, `general.finetune`, ...], `general.size_label`,
  `{arch}.block_count`, `.context_length`, `.embedding_length`, `.feed_forward_length`,
  `.attention.head_count`, `.attention.head_count_kv`, `.rope.freq_base` (f32),
  `.attention.layer_norm_rms_epsilon` (f32), `.attention.key_length` / `value_length` (if `head_dim`),
  `general.file_type` (0 F32, 1 F16, 32 BF16), llama only `llama.vocab_size` and
  `llama.rope.dimension_count`, `general.quantization_version`, (llama, if tokenizer_config has
  `add_prefix_space`) `tokenizer.ggml.add_space_prefix`, then the tokenizer.
- **Names and tensors** (`tensor_mapping.py`): `model.embed_tokens` → `token_embd`, `lm_head` →
  `output`, `model.norm` → `output_norm`, `model.layers.N.{input_layernorm, self_attn.{q,k,v,o}_proj,
  self_attn.{q,k}_norm, post_attention_layernorm, mlp.{gate,up,down}_proj}` → `blk.N.{attn_norm,
  attn_q, attn_k, attn_v, attn_output, attn_q_norm, attn_k_norm, ffn_norm, ffn_gate, ffn_up,
  ffn_down}`. `rotary_emb.inv_freq` is dropped. `output.weight` exists exactly when `lm_head.weight`
  does (`tie_word_embeddings` is not consulted).
- **Order**: shards in sorted file-name order (the index's file set, `base.py` 268), each shard's
  tensors sorted by name (`utility.py` 331), so `layers.10` precedes `layers.2`.
- **Types** (`base.py` 1660-1701): 1-D tensors, `*_norm.weight` and names not ending in `.weight`
  (biases) are F32; matrices take `--outtype`. BF16 sources go through f32 (exact); F16 output is
  numpy `astype(float16)` (round to nearest even, overflow to inf); BF16 output is
  `(n + 0x7fff + ((n >> 16) & 1)) >> 16` (round to nearest even). We refuse non-finite weights.
- **Llama 3.1 `rope_type: "llama3"`** (`LlamaModel.generate_extra_tensors`, `llama.py` 311;
  `hf_to_gguf::rope_freqs`): the converter writes no RoPE scaling key but generates
  `rope_freqs.weight`, F32 `[head_dim / 2]`, as the **first** tensor (it is counted in
  `general.size_label`). It computes in `torch.float32`: `freqs = 1 / base ** (arange(0, dim, 2) /
  dim)`, `wavelen = 2π / freq`, then 1 below `orig / high_freq_factor`, `factor` above
  `orig / low_freq_factor`, else `1 / ((1 - s) / factor + s)` with `s = (orig / wavelen - low) /
  (high - low)`. Bit-exactness needs torch's own operations: a Python number divided by a tensor is
  `t.reciprocal() * number`, `1 - t` is `rsub`, and the scalar-base `pow` is SLEEF 3.6
  `Sleef_powf4_u10` (AdvSIMD, fused multiply-add) on arm64. libm `powf` and correctly rounded
  powers each differ on about 2% of inputs, so we port SLEEF's `powf`. The port matched torch 2.16
  on 6.5M inputs, and the factors match on 11 parameter sets, including Llama 3.1 and 3.2 1B/3B
  (`tests/fixtures/llama3_rope_freqs.json`, `scripts/gen_llama3_rope_freqs_fixture.py`).
  `factor`, `low_freq_factor`, `high_freq_factor` and `original_max_position_embeddings` are
  required, as transformers 4.57 requires them. Each must be positive, with `high > low`.
  `rope_type` or the older `type` must say `llama3`. We refuse other keys, a `rope_theta` that
  differs from the top-level one, `rope_parameters` and `rope_scaling` that differ, and llama3 on
  non-Llama architectures. A synthetic Llama 3.1 directory converts to a whole file
  byte-identical to the reference converter's (llama.cpp tree of 2026-12-09, `--outtype f16`,
  fingerprint patched). rustmlx loads such a GGUF: a plain `llama` file's `rope_freqs.weight` becomes
  `Scaling::FreqDivisors` (llama.cpp's `freq_factors`; [FP_CONTRACT_ROPE.md](FP_CONTRACT_ROPE.md)).
- **llama Q/K permutation** (`LlamaModel.permute`, `llama.py` 176; applied in `modify_tensors` 267):
  `w.reshape(n_head, 2, rows/n_head/2, ...).swapaxes(1, 2)` for q (and its bias) with the head count
  and for k with the KV head count. Qwen2/Qwen3 are not permuted.
- **Tokenizer** (`_set_vocab_gpt2` `base.py` 2586, `get_vocab_base` 2169, `SpecialVocab`
  `vocab.py` 50-414): `tokenizer.ggml.model = "gpt2"`; `.pre` from the fingerprint (below);
  `.tokens` for ids 0..vocab_size (`[PAD{i}]`, type 5, for missing ids); `.token_type` (i32: 1 normal,
  3 control for added tokens that are special or look special (`<|...|>`, ...), 4 user-defined for
  the other added tokens, with `▁` replaced by a space); `.merges` (strings, or pairs joined by a
  space with spaces inside a part written as U+0120); special ids (u32) from tokenizer_config's
  `{bos,eos,unk,sep,pad,mask}_token` resolved through `added_tokens`, then config.json's
  `*_token_id` (lists ignored), in that insertion order; `add_bos/eos/sep_token` from the
  post-processor (ByteLevel sets bos/eos false; TemplateProcessing sets bos true when its first
  token is the bos, and sep from the pair template) then tokenizer_config; `tokenizer.chat_template`
  (`chat_template.jinja` > `chat_template.json` > tokenizer_config); `.normalizer.nfc`;
  `.clean_spaces`. Llama checkpoints must declare `tokenizer_class: PreTrainedTokenizerFast` (as
  Llama 3 repos do): otherwise `AutoTokenizer` picks `LlamaTokenizerFast`, which adds a default
  `<unk>` token to the vocabulary.
- **Pre-tokenizer fingerprint** (`get_vocab_base_pre` 2215): SHA-256 of Python's `str()` of
  `tokenizer.encode(chktxt)` (special tokens included). Supported: `0ef9807a...` llama-bpe (Llama 3),
  `e636dc30...`, `d4540891...`, `6e040dfe...` qwen2, `d30d75d9...` qwen35. We compute it with rustmlx's tokenizer.json
  implementation and a zero-dependency SHA-256. The converter's `tokenizer` is transformers'
  `AutoTokenizer`, which (4.57.6, `PreTrainedTokenizerFast.__init__`) rebuilds a **top-level**
  pre-tokenizer that has an `add_prefix_space` key with `tokenizer_config.json`'s
  `add_prefix_space` (default false; a non-boolean value makes the rebuild fail, which it ignores);
  a `Sequence` keeps its nested ByteLevel's flag. We apply the same override before hashing
  (`dir_pre_tokenizer_hash`). `--pre llama-bpe|qwen2|qwen35|deepseek-r1-qwen|pixtral` (ours only) names the
  pre-tokenizer for a tokenizer whose fingerprint is not in the table (the converter refuses those).
  When `tokenizer_config.json` names `tokenizer_class: LlamaTokenizerFast` (DeepSeek-R1-Distill-Qwen
  does), transformers replaces tokenizer.json's post-processor with one that adds the bos
  (`add_bos_token`, default true) and eos (`add_eos_token`, default false), so the fingerprint text
  starts with the bos token; we apply the same template before hashing. That gives the reference
  table's `deepseek-r1-qwen` hash (`b3f499bb4255…`), so DeepSeek-R1-Distill-Qwen is recognised
  without `--pre`. Without that template it would hash as plain `qwen2`. Such a config whose
  `unk_token` is missing, or not null and not in the vocabulary, is refused: transformers would add
  a default `"<unk>"` token, which changes the vocabulary.
- **`general.name` and friends** (`hf_to_gguf::metadata`, a port of gguf-py `metadata.py`
  `Metadata.load` / `apply_metadata_heuristic` / `get_model_id_components` / `id_to_title` /
  `set_gguf_meta_model`, and `base.py` `prepare_metadata`). First set wins:
  1. The `README.md` model card's YAML front matter: `name`/`model_name`, `author`/`model_author`/
     `model_creator`, `version`, `organization`, `description`, `finetune`, `basename`/`model_type`,
     `size_label`, `url`/`doi`/`uuid`/`repo_url` (written as `general.source.*`), `license` (a list
     joined by `,`), `license_name`, `license_link`; `tags` + `pipeline_tag` and `languages` +
     `language` are appended; `base_model` and `datasets` (strings, Hugging Face ids or URLs) become
     `general.base_model.N.*` / `general.dataset.N.*` with a count.
  2. `_name_or_path` in `config.json`, if it has at most one `/`: the name (title-cased), the
     organization, and the basename, finetune, version and size label from its dashed parts.
  3. The directory's last path component as given (Python's `Path.name`: `.` gives an empty name,
     which is not written), parsed the same way. So `--input .` (or `dir/.`) takes nothing from
     the directory's real name, exactly as `convert_hf_to_gguf.py .` does; without a card or
     `_name_or_path` it writes no `general.name`. Pass `--name NAME`, or the directory's real
     path (`--input ../my-model`, `--input "$PWD"`), to get one.

  `--name` then replaces `general.name` only, and `general.size_label` falls back to the parameter
  count (`utility.py` 21). The dashed-name parser follows the Python rules exactly: version parts
  (`v1.2`, `iter3`, `2507`), quant types (`Q4_K_M`, `BF16`), size labels after the first part
  (`7B`, `8x7B`, `A3B`, `small`, ...; `7b1` → `7.1B`; a size more than 7/8 away from the parameter
  count is a context length and joins the finetune, lower-cased), `chat`/`instruct`/`vision`/
  `lora` finetunes, and the basename from the leading parts. Empty strings are not written.

  **YAML.** We read a subset of YAML: top-level `key: value` lines with plain, quoted or one-line
  `[flow]` values, and block sequences of scalars, typed as PyYAML's `safe_load` types them
  (`yes`, `1.0`, `0x1f` are not strings), with the converter's two text fixes (`- no` quoted, tabs
  to two spaces). A plain value may also start on, or continue onto, indented lines
  (`base_model:` then `  Qwen/Qwen3-0.6B`); it is folded as PyYAML's `scan_plain` folds it (lines
  trimmed, one line break → a space, `n` blank lines → `n` newlines, a comment ends it). An
  indented block whose first line is `key:` is a nested mapping. Keys the converter does not read
  are skipped without being parsed (nested `model-index`, `widget`, `extra_gated_*` block
  scalars). A key it does read whose value is outside the subset (block scalar `|`/`>`, nested
  mapping, multi-line quoted or flow scalar, a mapping as a `base_model` entry, a date-like
  scalar) or that PyYAML rejects (a value starting with `,`, `]` or `}`, a quoted key followed by
  `:` and no space, a flow item containing `?`, `[`, `{` or `}`, text after a comment inside a
  multi-line scalar, `key: value` on a continuation line) is **refused** with an error, as is a
  non-string where the converter would write a string (it crashes on those). Character classes are ASCII where
  Python's are Unicode (`\d`, `isdecimal`), which only matters for non-ASCII digits in a name.

  **Evidence.** `scripts/gen_hf_metadata_fixtures.py` runs gguf-py's code on 317 cases (59 dashed
  directory names × 3 parameter counts, 12 `_name_or_path` values, 52 model cards including
  Qwen3- and Llama-3.1-style ones, CRLF, BOM, duplicates, values on the next line, folded
  multi-line scalars, 21 cards PyYAML rejects, `--name`) and 89 YAML scalars; the unit test
  `hf_to_gguf::metadata::agrees_with_gguf_py` gets the same keys, values and order on all 263
  the converter writes outside the cards marked as beyond our subset, and refuses the other 54
  (50 it crashes on, 4 we do not parse). Eight synthetic
  checkpoints with such names, cards and `_name_or_path` values convert to whole files
  byte-identical to `convert_hf_to_gguf.py --outtype f16` (with its fingerprint check patched for
  the synthetic tokenizers). 14 mutants of the port (title-case exception, bloom notation, the 7/8
  rule, word-size removal, trailing-version basename, the `/` count, key order, the Norway fix,
  card key priority, base-model repo URL, non-string entries, empty strings, the size-label
  fallback, canonicalised directory names) are all caught by that test.
- **Refused**: other architectures (e.g. Mistral, Mixtral, Phi-4, Gemma), RoPE scaling: a
  non-null `rope_scaling` or `rope_parameters` with any key other than `rope_theta` and
  `rope_type`/`type: "default"` (plus `partial_rotary_factor` and `mrope_*` on Qwen3.5;
  `hybrid_moe::check_rope_config`), except Llama `rope_type: "llama3"` (above); sentencepiece (`tokenizer.model`) or byte-fallback tokenizers, rerankers and
  sentence-transformers directories, multimodal or quantised checkpoints, unknown tensors.

`quantize --input <dir> --type q4_k_m` quantises the lossless conversion (F16 if every matrix is
F16, BF16 if every one is BF16, else F32) one tensor at a time as it is read from the
memory-mapped shards (`gguf_quantize::HfSource`, a `QuantSource` like an opened GGUF file), with no
intermediate file. The output is byte-identical to converting to a GGUF file and quantising that
(test `quantize_hf_stream`: synthetic llama with permuted Q/K, Llama 3.1 `rope_freqs`, qwen2,
qwen3 with mixed dtypes, Qwen3-MoE with v5 3-D experts, Qwen3.5 and Qwen3.5-MoE; K-quant mixes,
pure, legacy, imatrix types, `--tensor-type` / `--output-tensor-type`; 1 and 3 threads); the result
equals `convert_hf_to_gguf.py --outtype f16|bf16` + `llama-quantize` for F16/BF16 checkpoints. The
measurements below were taken with `llama-quantize` 1.1.1 (historical). The pinned reference is now
1.2.0, whose quantised files differ only in their 4-dimension tensor headers, and we now write those
too ([QUANTIZE.md](QUANTIZE.md), Reference pin).

## Measurements

| Directory | Compared with | Result |
|---|---|---|
| Qwen3-Embedding-0.6B weights as an f16 HF directory (Qwen3 tokenizer) | `convert_hf_to_gguf.py --outtype f16` | whole file identical (1,197,624,960 bytes) |
| the same weights as bf16 | `--outtype f16`, `bf16`, `f32` | whole files identical |
| synthetic llama (F16, untied, permuted Q/K, sampling config, chat template), qwen2 (BF16, tied, biases), qwen3 (F32 tied; BF16 untied) | `--outtype f16/bf16/f32` (fingerprint patched: synthetic tokenizers) | 12 / 12 whole files identical |
| synthetic llama/qwen2/qwen3 with dashed names (`Qwen3-0.6B-Instruct-v2`, `Meta-Llama-3.1-8B-Instruct`, `tiny-7b-32k`, `Mixtral-8x7B-v0.1`, ...), Qwen3- and Llama-3.1-style model cards, base models, datasets and `_name_or_path` values | `--outtype f16` (fingerprint patched) | 8 / 8 whole files identical |
| the f16 directory, `--type q4_k_m --imatrix` | `convert_hf_to_gguf.py` + `llama-quantize --imatrix` | whole file identical |
| Qwen3.5-9B (BF16, 4 shards, 18.0 GB), `--type q4_k_m` | the earlier two-step path (temporary BF16 GGUF, then quantise) | whole file identical (5,681,018,240 bytes); peak extra disk 23.6 GB -> 5.6 GB (the 18.0 GB temporary file is gone); max RSS 18.9-25.0 GB -> 14.0 GB, peak footprint 12.3-12.7 GB both; 34.9 s -> 26.8 s wall, warm page cache, all cores |

The real-weight directories were built from the F16 GGUF (no bf16 HF checkpoint of a supported
architecture was on disk; the MLX one is 4-bit), so the f16 one is exactly those weights.

- **Logits.** The converted GGUF loads in rustmlx with logits bit-identical to loading the directory
  directly (F16 from the f16 directory, BF16 from the bf16 one; GPU, all 151,669 logits of a 6-token
  prompt), and the synthetic llama/qwen2/qwen3 conversions too, on CPU and GPU.
- **llama.cpp.** 20 greedy tokens from `llama-simple` on our converted F16 file, from rustmlx on the
  same file and from rustmlx on the directory agree for 3 / 3 prompts ("The capital of France is",
  "def fibonacci(n):", "Once upon a time, in a small village,").
- **Fingerprints.** The directory fingerprint equals transformers 4.57.6's on the Qwen3 tokenizer
  (`e636dc30...`, qwen2), the Llama 3 and Qwen fixtures, and the GPT-2-style fixture (top-level
  ByteLevel with `add_prefix_space: true`) with `tokenizer_config.json` absent, `false`, `true`,
  `null` or naming `GPT2TokenizerFast` (test `converter_fingerprint_follows_transformers_add_prefix_space`).
  An earlier note here said our tokenizer inserted the prefix space before a leading newline
  differently from Hugging Face's. That was wrong: our tokenizer.json encoding equals `tokenizers`
  0.23.3's (0 mismatches on 946 leading/trailing-whitespace strings, covering `\n`, `\t`, `\r\n`,
  U+0085, U+00A0, U+2028, U+3000 and others, on each of the five fixture tokenizers, with
  `add_prefix_space` true at the top level, true inside a `Sequence`, and false). The difference
  was transformers' override above, which the fingerprint now follows. Four mutants of the override
  (none, default true, `null` read as false, reaching into a `Sequence`) are caught.
