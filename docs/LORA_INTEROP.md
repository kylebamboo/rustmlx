# LoRA interop with PEFT and Unsloth

rustmlx reads and writes LoRA adapters in Hugging Face PEFT's file layout, which is also
what Unsloth saves. This document records the facts the Rust side must match, read from
the sources below, and how the agreement is tested.

The bar is **forward-pass agreement**: a frozen base model plus an adapter gives the same
logits as PyTorch + PEFT within `LOGIT_TOL` (see [Tolerance](#tolerance)). Identical
training curves are not a goal.

## Sources (pinned)

| Package | Version | Where it was read |
|---|---|---|
| peft | 0.22.0 | the PyPI wheel (`pip install peft==0.22.0`); paths below are inside the `peft/` package (`src/peft/` on GitHub) |
| transformers | 5.27.0 | the PyPI wheel (Qwen3 reference forward, `save_pretrained` of the base fixture) |
| torch | 2.15.0 (CPU wheel) | reference arithmetic |
| unsloth | 2026.12.6 | the PyPI wheel (`pip download --no-deps unsloth`), read only, never run |
| unsloth_zoo | 2026.12.5 | the PyPI wheel, read only |

Line numbers refer to those exact versions.

## 1. Saved tensor names

`adapter_model.safetensors` (`SAFETENSORS_WEIGHTS_NAME`, `utils/constants.py:401`) holds one pair per
adapted module:

```
base_model.model.<module path>.lora_A.weight    [r, in_features]
base_model.model.<module path>.lora_B.weight    [out_features, r]
```

for example `base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight`. Details:

- **Prefix.** `base_model.model.` is the `PeftModel` → `LoraModel` → transformers model
  nesting; `<module path>` is the path inside the transformers `*ForCausalLM`, so the
  decoder's modules start with `model.` (hence `model.model.`). The paths have the form
  `model.layers.{i}.self_attn.{q,k,v,o}_proj` and `model.layers.{i}.mlp.{gate,up,down}_proj`.
- **No adapter name.** In memory the parameter is `...lora_A.default.weight`; saving drops
  the adapter name (`get_peft_model_state_dict`, `utils/save_and_load.py:202`, docstring and
  the "REMOVE ADAPTER NAME" step at `:403` via `BaseTuner._remove_adapter_name_from_key`,
  `tuners/tuners_utils.py:1645`). Loading re-inserts it before `.weight`
  (`_insert_adapter_name_into_state_dict`, `utils/save_and_load.py:465`).
- **`.weight` suffix.** `lora_A`/`lora_B` are `nn.Linear` modules (`tuners/lora/layer.py:267-268`:
  `nn.Linear(in_features, r, bias=False)`, `nn.Linear(r, out_features, bias=lora_bias)`), so
  their keys end in `.weight`. With `lora_bias=True` there is also `lora_B.bias`.
- **Embedding and `modules_to_save` targets.** A LoRA on `embed_tokens` saves
  `...embed_tokens.lora_embedding_A` [r, vocab] and `...lora_embedding_B` [hidden, r] with **no**
  `.weight` suffix (checked by saving one); rustmlx refuses it by name.
  `modules_to_save` saves full copies as `base_model.model.<path>.weight` (e.g.
  `base_model.model.model.norm.weight`, `base_model.model.lm_head.weight`). Note a subtle matching
  difference: PEFT checks `key.endswith(target)` without a dot boundary (so bare `"norm"` would also
  match `input_layernorm`, `q_norm`, etc.), whereas rustmlx matches on dot boundaries (`== target`
  or `endswith("." + target)`) and always writes `"{prefix}norm"` (never bare `"norm"`) to
  `adapter_config.json` so PEFT and rustmlx select the same modules. rustmlx supports decoder
  RMSNorms and untied dense `lm_head` via `LoraAdapter::load_into`, and refuses `embed_tokens`,
  tied/quantised `lm_head`, and hybrid-model norms.
- **File metadata** is `{"format": "pt"}` (`peft_model.py:422`). Tensors keep the dtype of the
  adapter parameters. PEFT's `get_peft_model(..., autocast_adapter_dtype=True)` (the default,
  `tuners/tuners_utils.py:667`) upcasts fp16/bf16 adapter weights to f32, so most adapters
  are f32. A loader should still accept f16/bf16 (widening is exact).
- `layers_to_transform=[1]` simply omits the other layers' keys.

## 2. Scaling

`LoraLayer.update_layer` (`tuners/lora/layer.py:223`), lines 282-285:

```python
if use_rslora:
    self.scaling[adapter_name] = lora_alpha / math.sqrt(r)
else:
    self.scaling[adapter_name] = lora_alpha / r
```

`r` and `lora_alpha` are per module. `LoraModel._create_and_replace`
(`tuners/lora/model.py:299-302`):

```python
r_key = get_pattern_key(lora_config.rank_pattern.keys(), current_key)
alpha_key = get_pattern_key(lora_config.alpha_pattern.keys(), current_key)
r = lora_config.rank_pattern.get(r_key, lora_config.r)
alpha = lora_config.alpha_pattern.get(alpha_key, lora_config.lora_alpha)
```

`get_pattern_key` (`utils/other.py:1633`) returns the **first** key, in dict order, for which
`re.match(rf"(.*\.)?({key})$", current_key)` succeeds; otherwise the default applies.
`current_key` is the module path inside the transformers model (e.g.
`model.layers.0.self_attn.q_proj`). So:

- a key matches a whole trailing run of dotted components: `q_proj`,
  `self_attn.q_proj` and `model.layers.0.self_attn.q_proj` all match layer 0's q_proj;
  `proj` does not.
- keys are regular expressions. `.` matches any character, and `^model...` anchors at the start.
- order matters. `adapter_config.json` is written with sorted keys **except** inside
  `rank_pattern`, `alpha_pattern` and `paca_indices_pattern`, whose insertion order is kept for
  exactly this reason (`config.py:36-40`, `_sort_keys` at `:58`). A reader must keep the
  JSON object order.
- rank and alpha are looked up independently. `use_rslora` applies to pattern ranks too.

**rustmlx accepts a subset of these keys.** A `rank_pattern` / `alpha_pattern` key may contain only
`[A-Za-z0-9_.]` with an optional leading `^` (`lora::config::check_pattern_key`); anything else
(`*`, `|`, `[...]`, `(...)`, `\d`, ...) is refused with `Error::Unsupported` rather than
approximated. Within that subset the match is PEFT's: `.` matches any one character, the key must
match a whole trailing run of dotted components, `^` anchors at the start, the first key in
insertion order wins, and `model.language_model.` paths read as `model.` (`lora::config::pattern_matches`).

The scale is a Python float (f64). It is applied as `tensor * scaling`, and PyTorch converts a
wrapped Python scalar to the tensor's dtype first. Measured: `x * (8/6)` equals
`x * torch.tensor(8/6, dtype=float32)` bit for bit, and differs from the f64 product
rounded once. So the effective multiplier is `f32(alpha / r)` (or `f32(alpha / sqrt(r))`),
computed in f64 and rounded once. The reference fixture records every module's `r`,
`alpha` and `scaling` under `"scales"`.

## 3. Forward

`lora.Linear.forward` (`tuners/lora/layer.py:1177-1216`), non-merged path with no variant
(not DoRA etc.):

```python
result = self.base_layer(x, *args, **kwargs)          # base output, its own dtype
torch_result_dtype = result.dtype
for active_adapter in self.active_adapters:
    ...
    x = self._cast_input_dtype(x, lora_A.weight.dtype)  # line 1203
    result = result + lora_B(lora_A(dropout(x))) * scaling   # line 1205
result = result.to(torch_result_dtype)                 # line 1216
```

- **Order.** `h = A·x` (dropout is identity at inference; `lora_dropout` is 0.0 by default
  anyway), then `u = B·h`, then `u * scaling`, then `result + that`. The scale is applied to
  the **B output**, not folded into A or B.
- **Casts.** `x` is cast to the LoRA weight dtype (`_cast_input_dtype`,
  `tuners/tuners_utils.py:2326`; a no-op if equal). With a bf16 base and f32 adapter, `result`
  is bf16 and the LoRA term is f32. `bf16 + f32` promotes to f32, so the sum is formed in f32
  and rounded **once** to bf16 by `result.to(torch_result_dtype)`.
- Merging (`merge_and_unload`, `W + scaling · B @ A`, `get_delta_weight`) is mathematically
  equal. In f32 on the fixtures it differs from the unmerged forward by ≤ 2.0e-7 relative
  (measured). `rustmlx` supports both the unmerged `--adapter` forward and deterministic
  dense merging (`LoraAdapter::merge_into` / `merge_attached`, `save_merged_checkpoint`,
  `examples/lora_merge`; [FP_CONTRACT_LORA_MERGE.md](FP_CONTRACT_LORA_MERGE.md)).

## 4. `adapter_config.json`

Written by `PeftConfigMixin.save_pretrained` (`config.py:160`): `self.to_dict()`, sets turned
into lists, `json.dumps(_sort_keys(...), indent=2)`. With PEFT 0.22.0, a plain
`LoraConfig(r=4, lora_alpha=8, target_modules=[...], task_type="CAUSAL_LM")` writes the keys
below (see `tests/fixtures/peft/*/adapter_config.json`):

```
alora_invocation_tokens: null   alpha_pattern: {}        arrow_config: null
astra_config: null              auto_mapping: null       base_model_name_or_path: "<id or path>"
bias: "none"                    corda_config: null       ensure_weight_tying: false
eva_config: null                exclude_modules: null    fan_in_fan_out: false
inference_mode: true            init_lora_weights: true  kasa_config: null
layer_replication: null         layers_pattern: null     layers_to_transform: null
loftq_config: {}                lora_alpha: 8            lora_bias: false
lora_dropout: 0.0               lora_ga_config: null     megatron_config: null
megatron_core: "megatron.core"  modules_to_save: null    monteclora_config: null
peft_type: "LORA"               peft_version: "0.22.0"   qalora_group_size: 16
r: 4                            rank_pattern: {}         revision: null
target_modules: [...]           target_parameters: null  task_type: "CAUSAL_LM"
trainable_token_indices: null   use_bdlora: null         use_dora: false
use_qalora: false               use_rslora: false        velora_config: null
```

Loading (`PeftConfigMixin.from_pretrained`, checked by loading hand-trimmed configs):

- **Required: only `peft_type`** (`MIN_EXPECTED_CONFIG_KEYS = {"peft_type"}`, `config.py:34`);
  without it PEFT raises `KeyError: 'peft_type'`.
- Everything else defaults to `LoraConfig`'s defaults: `r=8`, `lora_alpha=8`,
  `lora_dropout=0.0`, `use_rslora=false`, `target_modules=None`. With `None`, PEFT picks
  the per-architecture default `["q_proj", "v_proj"]` for llama/qwen2/qwen3
  (`TRANSFORMERS_MODELS_TO_LORA_TARGET_MODULES_MAPPING`, `utils/constants.py:67`). A config
  without `r` therefore fails on shape mismatch for any r≠8 adapter. In practice, `r`,
  `lora_alpha` and `target_modules` are required for a correct load, and `use_rslora`,
  `rank_pattern` and `alpha_pattern` are required whenever they are set.
- Unknown keys are ignored with a warning (`_check_and_remove_unused_kwargs`, `config.py:43`), for forward
  compatibility. rustmlx likewise ignores unknown keys that are null, false or empty, honours
  `use_dora: true` (`.lora_magnitude_vector` / `.lora_magnitude_vector.weight`) and
  `peft_type: "IA3"` (`.ia3_l` / `.ia3_l.weight`, `feedforward_modules`), and refuses unsupported
  non-default settings (`peft_type: "PREFIX_TUNING"`, `fan_in_fan_out`, `lora_bias`,
  `layer_replication`, `target_parameters`, `trainable_token_indices`, ...).
- A missing `task_type` loads as a bare `PeftModel`; the forward is the same.

**rustmlx writing.** `peft_type`, `r`, `lora_alpha`, `target_modules`, `use_rslora`,
`rank_pattern`, `alpha_pattern`, `bias: "none"`, `lora_dropout`, `task_type: "CAUSAL_LM"`,
`base_model_name_or_path` and `inference_mode` are enough for PEFT and Unsloth to load the
adapter. Keep `rank_pattern`/`alpha_pattern` in insertion order.

## 5. `target_modules`

Matching (`check_target_module_exists`, `tuners/tuners_utils.py:2481`):

- a **list**: a module is targeted if its path equals an entry or ends with `"." + entry`.
- a **string** (other than "all-linear"): a regex that must `fullmatch` the path.
- `layers_to_transform` / `layers_pattern` then filter by layer index, and
  `exclude_modules` / `modules_to_save` exclude.

**`"all-linear"`** (`_maybe_include_all_linear_layers`, `tuners/tuners_utils.py:2574`) collects
every `nn.Linear`/`Conv1D` in the model, minus the output embedding
(`model.get_output_embeddings()`, i.e. `lm_head`, tied or not). For Qwen3, Llama and Qwen2 causal LMs that is exactly
the seven projections of every block:
`q_proj k_proj v_proj o_proj gate_proj up_proj down_proj`. Since PEFT 0.22, the expanded
set **replaces** `target_modules` and is what gets saved: the `lora` fixture's config lists 14
full paths (`model.layers.0.mlp.gate_proj`, ...), not the string `"all-linear"` and not leaf
names. The list comes from a Python set, so its order is arbitrary; the fixture generator
fixes `PYTHONHASHSEED=0` to make it reproducible. A loader must accept full paths (by the
equality rule above) as well as leaf names and the literal `"all-linear"` (older PEFT and
hand-written configs).

## 6. Unsloth

Unsloth's `get_peft_model` (`unsloth/models/llama.py:5325`, `FastLlamaModel.get_peft_model`)
builds a plain `peft.LoraConfig` (`:5837-5865`) and calls PEFT's own `get_peft_model`
(`:5902`). `save_pretrained(..., save_method="lora")` goes through
`unsloth_save_model` (`unsloth/save.py:1741`), whose LoRA branch (`:1946-2025`) calls PEFT's
`model.save_pretrained` (`:2016`). **The adapter files are therefore plain PEFT files.** No
extra config fields or tensor naming. Differences in practice:

- **Defaults.** `r=16`, `lora_alpha=16`, `lora_dropout=0.0`, `bias="none"`,
  `use_rslora=False`, `random_state=3407`. `target_modules` is the explicit 7-name list
  `["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]`
  (`_DEFAULT_TARGET_MODULES`, `llama.py:3705`; LFM2 models use other names, `:3717`). The
  saved config carries leaf names, not full paths.
- **`finetune_last_n_layers=N`** becomes `layers_to_transform=[L-N..L-1]` (`:5440`, `:5814`).
  A regex `target_modules` with `layers_to_transform` is expanded to explicit module names
  (`_regex_targets_as_names`, `:5823`). So Unsloth adapters may have `layers_to_transform`
  set and keys for only some layers.
- **Embeddings.** Asking for `embed_tokens`/`lm_head` in `target_modules` moves them to
  `modules_to_save` (`_redirect_embedding_targets`, `:5665`), so the adapter contains full
  `embed_tokens.weight` / `lm_head.weight` copies (section 1), with `ensure_weight_tying`
  deciding whether tied pairs stay tied (`:5731`). rustmlx does not support this.
- **Base model id.** `base_model_name_or_path` is usually an `unsloth/...` repo id, often a
  bitsandbytes 4-bit variant (`...-bnb-4bit`). The adapter was trained against that
  quantised base. Forward agreement is defined against whichever base weights are loaded:
  the same dense weights on both sides.
- **Extra files** beside the adapter: tokenizer files and a model card (README.md with the
  `unsloth` tag). For multi-token-prediction models, a trained MTP head is saved next to
  the adapter (`_save_mtp_head_beside_saved_adapters`, `save.py:1473`). None of these affect
  the LoRA forward.
- `save_method="merged_16bit"` / `"merged_4bit"` write merged full models, not adapters.
  Those are ordinary model directories for `LlamaModel::load`.

## 7. Qwen3.5 (hybrid) module names

Read from unsloth 2026.12.6 / unsloth_zoo 2026.12.5 (same wheels as section 6) and the Qwen3.5-0.8B checkpoint:

- The linear-attention projections are `linear_attn.in_proj_qkv`, `in_proj_z`, `in_proj_b`,
  `in_proj_a`, `out_proj` (all `nn.Linear`; `conv1d` is an `nn.Conv1d`, not adapted by `all-linear` or
  Unsloth). `in_proj_qkvz` / `in_proj_ba` are Qwen3-Next's layout (`unsloth/utils/ulysses_hybrid.py:48`),
  refused at load by rustmlx.
- The published checkpoints are `Qwen3_5ForConditionalGeneration`. The decoder is under
  `model.language_model.`, so PEFT names a module `model.language_model.layers.{i}.linear_attn.in_proj_qkv`.
  Unsloth remaps its own saved state dicts to that layout (`_qwen3_5_vlm_state_dict_for_save`,
  `save.py:1603`).
- Unsloth's vision path builds `target_modules` as a regex (`get_peft_regex`,
  `unsloth_zoo/peft_utils.py:180`). It matches every `nn.Linear` leaf of the language layers whose path
  contains an attention or MLP tag (`attn` matches `linear_attn`), so all five linear-attention
  projections are included. The regex is saved as a string. rustmlx refuses string `target_modules`; a
  list of names works.

## 8. MoE per-expert PEFT layout (`mlp.experts.{0..E}.*`)

Official Hugging Face `Qwen2MoeForCausalLM` / `Qwen3MoeForCausalLM` safetensors checkpoints
(before `transformers` v5 fused `experts.gate_up_proj`) store routed experts as `nn.ModuleList`
of 2-D `nn.Linear` weights `model.layers.{i}.mlp.experts.{e}.{gate,up,down}_proj.weight` (`[out, in]`),
so PEFT saves 2-D adapter pairs `base_model.model.<prefix>layers.{i}.mlp.experts.{e}.{gate,up,down}_proj.lora_{A,B}.weight`
(`[r, in]` / `[out, r]`). `SparseMoe::load` accepts both `mlx-lm` packed 3-D `switch_mlp.*` and
official HF dense 2-D `experts.{0..E}.*` safetensors; `LoraAdapter::load` / `load_into` accepts
both 3-D `switch_mlp.*` and 2-D `experts.{0..E}.*` (requiring uniform `0..E` coverage and rank per
adapted projection); and `LoraAdapter::save_peft` (`lora_train --peft-experts`) unstacks 3-D expert
adapters into 2-D PEFT per-expert tensors ([FP_CONTRACT_LORA_MERGE.md](FP_CONTRACT_LORA_MERGE.md) §4).

## Fixtures and harness

`scripts/peft_reference.py` (dev-only; the venv setup is in its docstring) has three
commands:

- `fixtures --out crates/rustmlx/tests/fixtures/peft` regenerates the fixtures, byte for byte
  identical on rerun.
- `logits --model DIR [--adapter DIR] --tokens ...` prints PEFT's f32 logits as JSON.
- `compare A.json B.json` reports the gap.

`cargo run --release -p rustmlx --example peft_logits -- DIR tokens` prints rustmlx's logits
in the same format.

| Fixture | Contents |
|---|---|
| `base/` | `config.json` + `model.safetensors` from transformers' `save_pretrained`: Qwen3, 2 layers, hidden 64, 4 heads, 2 KV heads, head_dim 32, intermediate 80, vocab 96, tied embeddings, f32, `rope_parameters` (transformers v5 style) |
| `lora/` | `target_modules="all-linear"` (saved expanded), r=4, alpha=8, scale 2 |
| `rslora/` | 7 leaf names, r=4, alpha=8, `use_rslora`, scale 4 |
| `rank_pattern/` | `rank_pattern={"model.layers.0.self_attn.q_proj": 2, "q_proj": 6, "down_proj": 8}`, `alpha_pattern={"v_proj": 6, "layers.1.mlp.up_proj": 3}`; scales 4, 4/3, 1.5, 0.75, 1, 2 (order-sensitive: layer 0 q_proj gets r=2) |
| `reference_logits.json` | tokens, PEFT/PyTorch logits [10, 96] for `base` and each adapter, per-module `scales`, package versions |

Adapters are PEFT's own `save_pretrained` output, with nonzero A and B: B is randomised
after `get_peft_model`. The adapter reference logits come from reloading the saved files with
`PeftModel.from_pretrained`. The adapters move the logits by 3.2 (lora), 6.1 (rslora) and
2.5 (rank_pattern), against logits up to ~37.

## Tolerance

Measured on an M3 Ultra (PyTorch 2.15.0 CPU, single thread) on the fixtures. The metric is
the worst row-normalised gap `max_j |a − b| / max_j |b|`:

| Comparison | Gap |
|---|---|
| rustmlx base vs PyTorch f32 (10 fixture tokens) | 2.35e-7 (abs 7.6e-6) |
| rustmlx base vs PyTorch f32 (64 random tokens) | 2.1e-7 (abs 7.6e-6) |
| PyTorch f32 vs PyTorch f64 (base / adapters) | 1.7e-7 / ≤ 2.6e-7 |
| rustmlx base vs PyTorch f64 | 2.7e-7 |
| PEFT merged vs unmerged, f32 (3 adapters) | ≤ 2.0e-7 |
| rustmlx LoRA branch (snapshot) vs PEFT, 3 adapters | ≤ 2.3e-7 |
| adapter effect (adapter vs base logits) | 6.6e-2 to 1.7e-1 |

Element-wise relative error is the wrong metric: near-zero logits come out of cancelling
sums, and differ by up to 3e-4 relative (thousands of ulps) while being 1e-6 apart in absolute
terms. Both sides are equally "right" there.

**`LOGIT_TOL = 1e-5` row-normalised.** It sits about 40× above every valid implementation
measured: rustmlx, PyTorch f32, merged and unmerged LoRA are all within 2.7e-7 of each
other and of the f64 truth. It also sits more than 6000× below the smallest adapter effect,
so dropping one module's adapter, a wrong scale (alpha/r vs alpha/√r, a pattern resolved in
the wrong order) or bf16-rounded adapter weights (≈ 4e-3) all fail. The test also requires
the adapter logits to differ from the base logits by more than `1e3 × LOGIT_TOL`.

## Test

`crates/rustmlx/tests/peft_interop.rs` runs seven checks on every `make check`:

- `base_model_matches_pytorch`: loads `base/` with `LlamaModel::load`, checks `GPU == CPU` bit for
  bit, and verifies the gap to PyTorch is within `LOGIT_TOL`.
- `adapter_files_have_peft_layout`: checks key names, shapes against recorded per-module ranks, f32
  dtype, nonzero A/B, `format: pt` and config fields.
- `adapters_match_peft`: loads `lora`, `rslora`, and `rank_pattern` with `LoraAdapter::load`, checks
  `GPU == CPU` bit for bit, and verifies logits agree with PyTorch + PEFT within `LOGIT_TOL`.
- `per_module_scales_match_peft`: checks `LoraConfig::scale(r, alpha, use_rslora)` against every
  recorded `"scales"` entry (including non-dyadic `8/6`).
- `save_round_trip_matches_peft_files`: saves each fixture with `LoraAdapter::save` and checks exact
  keys, shapes, f32 bits, and `LoraConfig` round-trip.
- `merged_adapters_and_exported_checkpoints_match_peft`: merges each fixture into `base/` and exports
  a standalone checkpoint via `save_merged_checkpoint`, reloads with no adapter, checks `GPU == CPU`
  bit-exactness, and verifies PyTorch + PEFT agreement within `LOGIT_TOL`.
- `bf16_ordinary_lora_and_merge_match_peft`: converts `base/` to a `BF16` safetensors checkpoint and
  verifies `GPU == CPU` bit-exactness plus PyTorch + PEFT agreement for both unmerged (`bf16` base +
  `f32` adapter) and merged (`bf16` `merge_attached`) forwards.
