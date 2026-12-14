# C11 ABI & Python `ctypes` Bindings (`crates/capi`)

`crates/capi` (`rustmlx-capi`) exposes `rustmlx`'s bit-exact Tier-2 (`GPU == CPU` 0-ULP) runtime to C, C++, and Python without adding a single external Rust crate or third-party Python wheel.

## Components

- **Shared / static library:** `librustmlx_capi.dylib` (`.so` / `.dll`) and `librustmlx_capi.a`, built via:
  ```sh
  cargo build --release -p rustmlx-capi
  ```
- **C11 / C++17 header:** `crates/capi/include/rustmlx.h`
- **Zero-dependency Python `ctypes` package:** `crates/capi/python/rustmlx/__init__.py` (pure Python 3 stdlib `ctypes`)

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
