# C11 ABI & Python `ctypes` Bindings (`crates/capi`)

`crates/capi` (`rustmlx-capi`) exposes `rustmlx`'s bit-exact Tier-2 (`GPU == CPU` 0-ULP) runtime to C, C++, and Python without adding a single external Rust crate or third-party Python wheel.

## Components

- **Shared / static library:** `librustmlx_capi.dylib` and `librustmlx_capi.a`, built via:
  ```sh
  cargo build --release -p rustmlx-capi
  ```
- **C11 / C++17 header:** `crates/capi/include/rustmlx.h`
- **Zero-dependency Python `ctypes` package:** `crates/capi/python/rustmlx/__init__.py` (pure Python 3 stdlib `ctypes`)

**Platform:** macOS on Apple silicon only, like the rest of `rustmlx`. The crate links the Metal
framework unconditionally (`crates/metal/src/lib.rs`) and has no non-Apple backend, so it does not build
as a `.so` or `.dll`; CI and the test suite run on macOS only.

## FFI safety model

1. **Generation-safe opaque handles (`uint64_t`):** Rust objects (`Array`, `Tokenizer`, `LlamaModel`, `KvCache`, `BertModel`) never cross the FFI boundary as raw pointers. They reside in process-wide `Mutex<HashMap<u64, _>>` registries keyed by monotonically increasing non-zero `u64` IDs (`1, 2, ...`). Passing `0`, a forged ID, or an already-freed handle returns `RX_ERR_INVALID_HANDLE` (`6`) deterministically instead of causing use-after-free UB.
2. **No unwinding across `extern "C"`:** Every exported entry point wraps its body in `std::panic::catch_unwind` and returns an `rx_status` code (`RX_OK = 0`, `RX_ERR_INVALID_ARGUMENT = 1`, `RX_ERR_FORMAT = 2`, `RX_ERR_IO = 3`, `RX_ERR_UNSUPPORTED = 4`, `RX_ERR_INTERNAL = 5`, `RX_ERR_INVALID_HANDLE = 6`).
3. **Null checks & thread-local diagnostics:** Every pointer argument is validated before slice construction. On any non-zero status, `rx_last_error()` returns a thread-local NUL-terminated UTF-8 message valid until the next `rx_*` call on the same thread.

## C11 quick start

Compile against `crates/capi/include/rustmlx.h` and link `-lrustmlx_capi`:

```c
#include "rustmlx.h"
#include <assert.h>
#include <stdio.h>

int main(void) {
    const float vals[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    const size_t shape[2] = {2, 2};
    rx_array_handle g1 = 0, g2 = 0;

    if (rx_array_from_f32(vals, 4, shape, 2, RX_DEVICE_GPU, &g1) != RX_OK) {
        fprintf(stderr, "error: %s\n", rx_last_error());
        return 1;
    }
    assert(rx_array_matmul(g1, g1, &g2) == RX_OK);

    float out[4] = {0};
    assert(rx_array_to_f32(g2, out, 4) == RX_OK);
    printf("[[%.1f, %.1f], [%.1f, %.1f]]\n", out[0], out[1], out[2], out[3]);

    rx_array_free(g1);
    rx_array_free(g2);
    return 0;
}
```

```sh
cc -std=c11 -Wall -Wextra -Werror -I crates/capi/include app.c \
  -L target/release -lrustmlx_capi -Wl,-rpath,"$PWD/target/release" -o app
```

## Python `ctypes` quick start

Point `PYTHONPATH` at `crates/capi/python` (override the library path with `RUSTMLX_CAPI_LIB` if `target/release` or `target/debug` is outside the repo tree):

```python
import rustmlx as rx

# 1. Lazy bit-exact Array ops (Device.GPU and Device.CPU produce identical IEEE-754 bits)
a = rx.Array.from_f32([1.5, -0.5, 2.0, 0.25, -1.0, 3.0], [2, 3], rx.Device.GPU)
b = rx.Array.from_f32([0.5, 1.0, -1.5, 2.0, 0.25, -0.75], [3, 2], rx.Device.GPU)
y = (a @ b).softmax(-1)
print(y.shape, y.to_list())

# 2. Causal LLM inference (Llama, Qwen, Mixtral, Phi-4, Gemma 4, ...) from GGUF or SafeTensors
tok = rx.Tokenizer.from_gguf("model.gguf")          # or rx.Tokenizer.from_file("tokenizer.json")
model = rx.LlamaModel.load_gguf("model.gguf", rx.Device.GPU)
prompt = tok.encode("What is the capital of France?", add_special_tokens=True)
out_ids = model.generate_greedy(prompt, max_new_tokens=32)
print(tok.decode(out_ids, skip_special_tokens=True))

# 3. BERT / nomic-bert embeddings with Matryoshka truncation & L2 normalization
emb_tok = rx.Tokenizer.from_gguf("nomic-embed-text-v1.5.Q8_0.gguf")
bert = rx.BertModel.load_gguf("nomic-embed-text-v1.5.Q8_0.gguf", rx.Device.GPU)
vec = bert.embed(
    emb_tok.encode("search_query: pure Rust Metal runtime", add_special_tokens=True),
    pooling=rx.Pooling.MEAN,
    truncate_dim=256,
    normalize=True,
)
print(vec.shape, vec.to_list()[:4])
```

## What the C API and Python package expose

Everything is in `crates/capi/include/rustmlx.h`, mirrored one to one by `crates/capi/python/rustmlx`:

| Object | C functions | Python |
|---|---|---|
| `Array` | `rx_array_from_f32` / `_from_u32`, `_eval`, `_ndim`, `_size`, `_dtype`, `_device`, `_shape`, `_astype`, `_to_device`, `_to_f32`, `_to_bits`, `_add`, `_mul`, `_matmul`, `_softmax`, `_rms_norm`, `_layer_norm`, `_swiglu`, `_free` | `Array` (`+`, `*`, `@`, `.softmax`, `.rms_norm`, `.layer_norm`, `Array.swiglu`, `.on`, `.to_list`, `.to_bits`) |
| `Tokenizer` | `rx_tokenizer_from_file` / `_from_json` / `_from_gguf`, `_vocab_size`, `_encode`, `_decode`, `_free` | `Tokenizer` |
| `LlamaModel` | `rx_model_load_safetensors(dir)` / `rx_model_load_gguf(path)`, `rx_model_vocab_size`, `rx_model_hidden_size`, `rx_model_forward`, `rx_model_generate_greedy`, `rx_sampler_params_default` + `rx_model_generate`, `rx_model_lora_load` / `_lora_detach` / `_has_lora`, `rx_model_set_exec_mode` / `rx_model_exec_mode`, `rx_model_free` | `LlamaModel.load_safetensors` / `.load_gguf`, `.forward`, `.generate_greedy`, `.generate` (`SamplerParams`), `.load_lora` / `.detach_lora` / `.has_lora`, `.exec_mode` (`ExecMode`), `.new_cache` |
| `KvCache` | `rx_cache_new(model)`, `rx_cache_len` (tokens cached), `rx_cache_free` | `KvCache` (`len(cache)`, `.close()`) |
| `BertModel` | `rx_bert_load_safetensors` / `_load_gguf`, `rx_bert_embedding_dim`, `rx_bert_forward`, `rx_bert_embed` (pooling, Matryoshka `truncate_dim`, `normalize`), `rx_bert_free` | `BertModel` |

Incremental decoding goes through a cache: create one with `rx_cache_new(model, &cache)` (Python
`model.new_cache()`), call `rx_model_forward(model, cache, tokens, n, last_only, &logits)` with the prompt
and then one token at a time; each call appends its tokens to the cache and returns the logits as an
`Array` handle (only the last position's row when `last_only`). `rx_model_generate_greedy` runs a whole
greedy generation on a fresh internal cache and returns token ids.

### Sampled generation

`rx_model_generate(model, prompt, n, &params, out, capacity, &out_len)` runs the full reference-order
sampler chain (`docs/FP_CONTRACT_SAMPLING_EXT.md`) on a fresh internal cache. `rx_sampler_params_t`
mirrors `SamplerChainParams` field for field (temperature, `top_k`, `top_p`, `min_keep`, `min_p`,
`typical_p`, `top_n_sigma`, repeat / frequency / presence penalties with `repeat_last_n`, DRY
multiplier / base / allowed length / `dry_penalty_last_n` / sequence breakers, XTC probability /
threshold, Mirostat 0 or 2 with `tau` / `eta`), plus `seed`, `max_new_tokens` and stop token ids. `struct_size` above 64 KiB is refused (`RX_ERR_INVALID_ARGUMENT`) in both `rx_sampler_params_default` and `rx_model_generate`. The size query (`out_tokens == NULL`, `capacity == 0`) also resolves the model handle. The
tokens are exactly those of the Rust call

```rust
let mut state = SamplerState::new(&params, breakers, &prompt);
model.generate_with_sampler(&prompt, max_new_tokens, &stop, &params, &mut state, Key::new(seed), |_| {})
```

where `breakers` come from `dry_breakers_from_tokenizer(dry_tokenizer, dry_sequence_breakers)` when
`dry_tokenizer` is a tokenizer handle and DRY is active, and are empty (`DryBreakers::default()`)
otherwise. With the defaults (temperature 0) it equals `rx_model_generate_greedy`.

The struct is versioned by its leading `struct_size` field. Always initialise it with
`rx_sampler_params_default(&p, sizeof p)` before overriding fields. The library refuses a size below
v1 (144 bytes, `RX_ERR_INVALID_ARGUMENT`), a non-zero `reserved` field, and a larger struct (from a newer
header) whose bytes past the fields it knows are not zero (`RX_ERR_UNSUPPORTED`). Later versions
only append fields whose zero value means "default". The output needs `capacity >= max_new_tokens`.
`out == NULL && capacity == 0` is a size query: it validates the parameters and returns
`max_new_tokens` in `out_len` without generating.

Python: `model.generate(prompt, max_new_tokens, rx.SamplerParams(temperature=0.8, top_k=40, seed=7),
stop_tokens=..., dry_tokenizer=tok, dry_sequence_breakers=[...])`.

### LoRA adapters

`rx_model_lora_load(model, path)` attaches an adapter to the model handle. A directory is a PEFT
adapter loaded with `LoraAdapter::load_into` (including `modules_to_save`). A file is a GGUF LoRA
loaded with `LoraAdapter::load_gguf` and `install_into`. Loading replaces any attached adapter, and
on error the model is unchanged. `rx_model_lora_detach(model, &was_attached)` is
`LoraAdapter::detach_from`: it restores the base weights, and later forwards are bit-for-bit the
base model's. `rx_model_has_lora` reports whether an adapter is attached. Python:
`model.load_lora(path)`, `model.detach_lora()`, `model.has_lora`.

A path to a single PEFT file (`adapter_model.safetensors`, `adapter_config.json`) is
`RX_ERR_INVALID_ARGUMENT` naming the two accepted kinds (PEFT directory, GGUF LoRA file).

**KV caches go stale.** Attaching or detaching an adapter (and changing the exec mode) changes what the
model computes, so a `KvCache` made earlier holds keys and values from the old weights. Every model
carries an epoch that these changes advance and every cache records the epoch it was created at;
`rx_model_forward` with an older cache returns `RX_ERR_INVALID_ARGUMENT` ("stale KV cache") and the
caller frees it and creates a new one with `rx_cache_new`. A cache also only works with the model
handle it was created for. Setting the same exec mode, or detaching when nothing is attached, does not
invalidate caches.

**Panics during an update.** If a LoRA load or exec-mode update panics (reported as `RX_ERR_INTERNAL`),
the model's lock is poisoned and its weights may be half-modified: every call except
`rx_model_lora_detach` and `rx_model_free` returns `RX_ERR_INTERNAL` ("model unusable"). A
successful `rx_model_lora_detach` restores the base weights (when an adapter is attached), clears the
poison and invalidates old caches. If the panic hit an adapter install after it began swapping
`modules_to_save` weights (`LlamaModel::install_in_progress`), they may be half-installed with nothing
recording which, so detach refuses ("model unrecoverable") and `rx_model_free` is the only way out.

### Execution mode

`rx_model_set_exec_mode(model, RX_EXEC_MODE_EXACT | RX_EXEC_MODE_FAST)` and `rx_model_exec_mode` set
and read `LlamaModel::exec_mode` for every later forward and generation on that handle. The default
stays `RX_EXEC_MODE_EXACT` (T2, GPU == CPU 0-ULP). `RX_EXEC_MODE_FAST` selects the T1 hardware
kernels on the GPU, which are not bit-exact against the CPU. Python: `model.exec_mode = rx.ExecMode.FAST`.

Models sit behind a read-write lock: forwards and generations on one handle may run concurrently,
while LoRA load / detach and the exec-mode switch wait for them and take exclusive access.

Not exposed: steering, KV-cache options (`KvCacheConfig`: window, quantised KV, chunked prefill),
sampled generation continuing a caller's cache, `GgufLoadOptions` (`--f32-residual`), multi-adapter
LoRA banks with per-adapter scales, batched BERT embedding (`embed_batch`), and training.
