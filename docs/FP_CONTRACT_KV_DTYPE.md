# KV cache storage dtype (bf16 keys and values over f32 activations by default)

Part of the floating-point contract ([FP_CONTRACT.md](FP_CONTRACT.md), section "KV cache modes", which
this file extends). Notation as there: `R` is store-then-load in the activation dtype; positions,
visible sets, layouts and schedules are those of "KV cache modes".

## The store dtype

On a model whose activation dtype is **f32** (GGUF models, f32 safetensors) an unquantised cache
stores every cached key and value in a **store dtype**, rounded on write and widened exactly on
read. Activations, queries, scores, probabilities, outputs and every intermediate rounding of
attention stay f32.

| `KvCacheConfig::store_dtype` (`--kv-dtype`) | f32 activations, unquantised | f32, quantised (Q8/Q4) | bf16 / f16 activations |
|---|---|---|---|
| `None` (`default`) | **bf16 (the default)** | packed rows (no store dtype) | the activation dtype |
| `Some(F32)` (`f32`) | f32: the f32 cache (opt-in) | packed rows | refused |
| `Some(BF16)` / `Some(F16)` (`bf16` / `f16`) | bf16 / f16 | **refused** (rule below) | the activation dtype if equal, else refused |

- **A documented definition change (2026-12-12).** Before it, the default stored f32 under f32
  activations; now it stores bf16 (`kvcache::DEFAULT_F32_STORE`), so the default logits of an
  f32-activation model change, and `Some(F32)` (`--kv-dtype f32`) gives the old bits exactly.
  Models with bf16/f16 activations, and quantised caches, are unchanged. The reason: half the KV
  bytes and less attention traffic (the cache llama.cpp keeps in f16), at a measured quality cost
  (docs/inference.md, "Long context").
- **A different model** from the f32 cache in the contract's sense: its logits differ by the
  rounding of K and V, and nothing here promises they are close (closeness is measured and
  reported, never assumed). Under every store dtype, **GPU == CPU bit for bit** (T2),
  deterministic, and fusion never changes a bit.
- **The cacheless forward** (`LlamaModel::hidden_states`, the training path, `eval_ppl` without
  `--kv-dtype`) attends over the unrounded f32 keys and values: it equals a cached prefill's rows
  with the f32 store (as before), not with the bf16 default.
- Refused when the cache is created (`LlamaModel::new_cache_with`): a 16-bit store under bf16 or f16
  activations other than the activation dtype (bf16 → f16 and f16 → bf16 are not widenings), f32
  under 16-bit activations, and an explicit 16-bit store with a quantised cache.

## Rule: exclusive with quantised storage

An explicit 16-bit store (`store_dtype` f16/bf16 other than the activation dtype) and `quant`
(Q8, and the Q4 experiment) are **mutually exclusive**: `LlamaModel::new_cache_with` refuses the
combination before any token (`KvCacheConfig::check_activation`, which knows the activation dtype).
With `quant` set, the bf16 default does not apply (`store_dt` is the activation dtype), and
`store_dtype` equal to the activation dtype combines with `quant` as the default does. Reason: both
define the stored representation of a cached (token, KV head) row, one as a 16-bit float per value,
the other as packed affine codes whose scale and bias are stored in the activation dtype. A row has
exactly one representation; composing the two (16-bit floats quantised, or codes with 16-bit
parameters under f32 activations) would be a third format this contract does not define. A
quantised cache is already smaller than a 16-bit one.

## Write: one rounding per element

A forward call's new K rows (post-RoPE, f32) and V rows are converted, element by element, with
the contract's f32 → storage conversion ("Conversions"; `reference::kvcache::store_kv`, which is
`Dtype::store` of the storage dtype), before they enter the cache:

- round to nearest, ties to even; overflow to ±inf; a NaN becomes the dtype's canonical NaN;
- bf16: by the owned bit manipulation (`rx_f32_to_bf16` ↔ `reference::fp::f32_to_bf16`), keeping
  subnormal f32 inputs exactly as the CPU rounds them (no DAZ; hardware `bfloat()` is never used);
- f16: IEEE half rounding (the measured-exact hardware `half()`), including f16 subnormal results.

The conversion is exactly `astype(store_dtype)` of the new rows: no arithmetic, no flush. The
rounded rows are what the cache holds; the f32 rows are not kept. A grown buffer's padding rows
are +0 in the store dtype (bit copies, as in the f32 cache); attention never reads them.

## Read: exact widening, f32 attention

Every attention path reads a cached value with the exact widening of "Conversions"
(`Dtype::load` ↔ `RxBF16::load` / `RxF16::load`: bf16 → f32 a bit shift, f16 → f32 exact; raw
subnormal bits survive), at the point
where the f32 cache would load the f32 value, and then computes exactly as in the f32 cache.
**Definition:** every attention row of this mode is the row the same mode with an f32 cache computes,
with every cached K and V row, the current call's own rows included, replaced by its widened
rounded copy `load(store(x))`. Equivalently, every attention op over a 16-bit store with f32
queries is the f32 op over `k.astype(F32)`, `v.astype(F32)`. The rounding sequences, chains, trees
and orders are those of the f32 definitions, unchanged; the DAZ/FTZ rules of the f32 ops apply to
the widened values as to any f32 input.

Per path (each the f32 cache's path, reading 16-bit stores):

| Path | Reads | Kernels (GPU) |
|---|---|---|
| exact attention, full mode, decode (Tq ≤ 4) | the stores in place (head-strided views) | `attn_scores`, `attn_softmax`, `attn_pv` |
| exact attention, full mode, prefill | the stores in place; the causal-skip predicate bounds the widened K and V | `attn_bound_part`, `attn_scores_mm`, `attn_softmax_mm`, `attn_pv_mm` (both P·V tiles) |
| exact attention, Tk = 0 | nothing | `attention` |
| flash attention, decode and prefill | the stores in place | `flash_decode_*`, `flash_prefill_*`, `flash_combine` |
| window / sinks, decode (single row) | through the ring map | `kv_scores`, `kv_softmax`, `kv_pv` |
| window / sinks, multi-row (exact) | the call's key range gathered (bit copies of 16-bit rows), then widened to a dense f32 copy | the f32 multi-row schedule (matmul, `kv_softmax_dots`, matmul, `kv_pv_fix`) unchanged |
| flash over window / sinks, any rows ([FP_CONTRACT_FLASH_KV.md](FP_CONTRACT_FLASH_KV.md)) | the stores in place through the ring map: no gather, no widened copy | `flash_decode_*`, `flash_prefill_*` (16-bit row reader), `flash_combine_f32` |
| chunked prefill, rollback | as the calls above; saved ring rows are bit copies in the storage dtype | (none of its own) |

Mixed kernels are the f32 kernels instantiated with a second storage type for K and V
(`T = f32` for Q, O, scores and probabilities; `KV::load` for K and V in registers). Pipeline names
add the storage dtype: `attn_scores_f32_kvbf16`, `flash_decode_r4_d1_f32_kvf16`,
`kv_scores_kvbf16_f32`, ... The f32 kernels and their names are unchanged.

**Kernel selection.** Every schedule choice (decode vs prefill rows, prefill pass rows, P·V tile,
flash decode R, KV-attention query chunks) is the f32 cache's rule, a function of the activation
dtype (f32) and the shapes, with one static rule of its own: the flash prefill threadgroup is 256
threads over 16-bit K/V (128 over f32 K/V with D ≤ 128), measured faster on M3 Ultra (`flash.rs`
`prefill_threads`, locked by its test). Any choice gives the same bits.

**The causal-skip predicate** of exact prefill attention bounds `max|q|`, `max|k|`, `max|v|` over the
widened values with the f32 limit (1e37): the scores are f32, and widening never changes a
magnitude, so the skip argument holds as for f32.

**Chunked prefill** gives, row for row, the logits of one call over the whole prompt exactly as with
the f32 cache (window modes exact; full mode up to the zero-sign corner), because the cache contents
depend only on the rounded rows, never on how the prompt was split. A cached decode step equals the
matching prefill row wherever it does with the f32 cache.

**Flash attention** with this mode follows the f32 cache's rules for which cache modes flash serves
(the storage dtype adds no refusal and lifts none).

## Memory and `kvcache::estimate`

- Stores: `D · 2` bytes per (token, KV head) row of K and of V (half the f32 cache), in every term
  that counts stored rows (`bytes`, `bytes_per_token`, growth overlap, rollback copies).
- Conversion buffers: a call's rounded new rows (`Hkv · T · D · 2` bytes for each of K and V per
  layer, T the call's rows: a chunk, or the whole prompt without one) are counted with the per-layer
  temporaries (`transient_bytes`, the layers alive before eval's flush).
- Window multi-row, exact attention only: the gathered range in the storage dtype plus its
  widened f32 copy. Flash over the window reads the stores in place: no gather term.
- Attention scratch (scores, probabilities, flash partials) is f32 as before.
- The CPU stream gathers the stores' stored bits as before (counted at the storage dtype's size).

## Not promised

Closeness to the f32 cache (measured, docs/inference.md); the default's bits before the 2026-12-12
change (they are `--kv-dtype f32`'s); f16/bf16 storage under 16-bit activations other than their own
(refused); an explicit 16-bit store with quantised storage (refused, above); autodiff through
attention over a 16-bit store with f32 queries (refused: training uses the cacheless forward).

## Evidence

`rustmlx/tests/kv_dtype.rs` and `reference::kvcache`: the write equals
`reference::kvcache::store_kv` on both streams (RNE ties, NaN of both signs, overflow at ±65520,
f16 subnormal results, bf16 subnormal inputs); for every
attention path above (exact decode and prefill, both P·V tiles, forced passes, causal skip on and
off, a -0 output through the skip correction; flash decode with one and several segments, flash
prefill; window and sinks decode and
multi-row, ring wrapped) GPU == CPU == the f32 op over the widened copies; chunked == one-shot and
decode == prefill on synthetic models with f16 and bf16 stores; the refusals (Q8, Q4, 16-bit
activations); the estimate's store and conversion terms, and a measured cache size equal to it.
Mutants killed: the write rounding by truncation instead of RNE (GPU and CPU); a kernel loading K or V
without the widening (the bits reinterpreted as the activation dtype), in exact decode scores and
P·V, the causal-skip bound and its -0 correction, flash decode and prefill, and window KV attention;
K/V byte offsets in the activation dtype; the CPU stream loading K/V in the activation dtype.
