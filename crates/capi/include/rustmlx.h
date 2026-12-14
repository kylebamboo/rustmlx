/*
 * rustmlx C ABI header (C11 / C++17 compatible, zero external dependencies).
 *
 * Handle design:
 * - Every opaque object (`rx_array_handle`, `rx_tokenizer_handle`, `rx_model_handle`,
 *   `rx_cache_handle`, `rx_bert_handle`) is a non-zero 64-bit generation-checked integer handle
 *   (`uint64_t`, `0` = invalid/null handle) backed by a thread-safe Rust registry.
 * - Passing `0`, an unknown handle, or an already-freed handle never causes undefined behaviour:
 *   it returns an `rx_status_t` error code and populates the thread-local `rx_last_error()` string.
 * - Panics cannot cross the FFI boundary (`catch_unwind` converts any panic to `RX_ERR_INTERNAL`).
 */
#ifndef RUSTMLX_H
#define RUSTMLX_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef uint64_t rx_array_handle;
typedef uint64_t rx_tokenizer_handle;
typedef uint64_t rx_model_handle;
typedef uint64_t rx_cache_handle;
typedef uint64_t rx_bert_handle;

typedef enum rx_status_t {
    RX_OK = 0,
    RX_ERR_INVALID_ARGUMENT = 1,
    RX_ERR_FORMAT = 2,
    RX_ERR_IO = 3,
    RX_ERR_UNSUPPORTED = 4,
    RX_ERR_INTERNAL = 5,
    RX_ERR_INVALID_HANDLE = 6
} rx_status_t;

typedef enum rx_device_t {
    RX_DEVICE_GPU = 0,
    RX_DEVICE_CPU = 1
} rx_device_t;

typedef enum rx_dtype_t {
    RX_DTYPE_F32 = 0,
    RX_DTYPE_F16 = 1,
    RX_DTYPE_BF16 = 2,
    RX_DTYPE_U32 = 3
} rx_dtype_t;

typedef enum rx_pooling_t {
    RX_POOLING_DEFAULT = -1,
    RX_POOLING_NONE = 0,
    RX_POOLING_MEAN = 1,
    RX_POOLING_CLS = 2,
    RX_POOLING_LAST = 3
} rx_pooling_t;

/* Version & thread-local diagnostics */
const char *rx_version(void);
const char *rx_last_error(void);
void rx_clear_error(void);

/* Array lifecycle & inspection */
rx_status_t rx_array_from_f32(
    const float *data,
    size_t data_len,
    const size_t *shape,
    size_t ndim,
    rx_device_t device,
    rx_array_handle *out_handle
);
rx_status_t rx_array_from_u32(
    const uint32_t *data,
    size_t data_len,
    const size_t *shape,
    size_t ndim,
    rx_device_t device,
    rx_array_handle *out_handle
);
rx_status_t rx_array_eval(rx_array_handle handle);
rx_status_t rx_array_ndim(rx_array_handle handle, size_t *out_ndim);
rx_status_t rx_array_size(rx_array_handle handle, size_t *out_size);
rx_status_t rx_array_dtype(rx_array_handle handle, rx_dtype_t *out_dtype);
rx_status_t rx_array_device(rx_array_handle handle, rx_device_t *out_device);
rx_status_t rx_array_shape(rx_array_handle handle, size_t *out_dims, size_t capacity);
rx_status_t rx_array_astype(rx_array_handle handle, rx_dtype_t dtype, rx_array_handle *out_handle);
rx_status_t rx_array_to_device(rx_array_handle handle, rx_device_t device, rx_array_handle *out_handle);
rx_status_t rx_array_to_f32(rx_array_handle handle, float *out_data, size_t capacity);
rx_status_t rx_array_to_bits(rx_array_handle handle, uint32_t *out_bits, size_t capacity);
rx_status_t rx_array_free(rx_array_handle handle);

/* Bit-exact Tier-2 tensor operations */
rx_status_t rx_array_add(rx_array_handle a, rx_array_handle b, rx_array_handle *out_handle);
rx_status_t rx_array_mul(rx_array_handle a, rx_array_handle b, rx_array_handle *out_handle);
rx_status_t rx_array_matmul(rx_array_handle a, rx_array_handle b, rx_array_handle *out_handle);
rx_status_t rx_array_softmax(rx_array_handle x, intptr_t axis, rx_array_handle *out_handle);
rx_status_t rx_array_rms_norm(rx_array_handle x, rx_array_handle weight, float eps, rx_array_handle *out_handle);
rx_status_t rx_array_layer_norm(
    rx_array_handle x,
    rx_array_handle weight,
    rx_array_handle bias,
    float eps,
    rx_array_handle *out_handle
);
rx_status_t rx_array_swiglu(rx_array_handle gate, rx_array_handle up, rx_array_handle *out_handle);

/* Tokenizer (Hugging Face tokenizer.json BPE / WordPiece and GGUF BPE / SPM / WPM) */
rx_status_t rx_tokenizer_from_file(const char *path, rx_tokenizer_handle *out_handle);
rx_status_t rx_tokenizer_from_json(const char *json_utf8, size_t json_len, rx_tokenizer_handle *out_handle);
rx_status_t rx_tokenizer_from_gguf(const char *path, rx_tokenizer_handle *out_handle);
rx_status_t rx_tokenizer_vocab_size(rx_tokenizer_handle handle, size_t *out_vocab_size);
rx_status_t rx_tokenizer_encode(
    rx_tokenizer_handle handle,
    const char *text_utf8,
    size_t text_len,
    bool add_special_tokens,
    uint32_t *out_ids,
    size_t capacity,
    size_t *out_len
);
rx_status_t rx_tokenizer_decode(
    rx_tokenizer_handle handle,
    const uint32_t *ids,
    size_t ids_len,
    bool skip_special_tokens,
    char *out_utf8,
    size_t capacity,
    size_t *out_len
);
rx_status_t rx_tokenizer_free(rx_tokenizer_handle handle);

/* Causal Decoder Models (`LlamaModel`: SafeTensors & GGUF) + KV Cache */
rx_status_t rx_model_load_safetensors(const char *dir_path, rx_device_t device, rx_model_handle *out_handle);
rx_status_t rx_model_load_gguf(const char *gguf_path, rx_device_t device, rx_model_handle *out_handle);
rx_status_t rx_model_vocab_size(rx_model_handle handle, size_t *out_vocab_size);
rx_status_t rx_model_hidden_size(rx_model_handle handle, size_t *out_hidden_size);
rx_status_t rx_cache_new(rx_model_handle model, rx_cache_handle *out_handle);
rx_status_t rx_cache_len(rx_cache_handle cache, size_t *out_len);
rx_status_t rx_cache_free(rx_cache_handle cache);
rx_status_t rx_model_forward(
    rx_model_handle model,
    rx_cache_handle cache,
    const uint32_t *tokens,
    size_t tokens_len,
    bool last_only,
    rx_array_handle *out_logits
);
rx_status_t rx_model_generate_greedy(
    rx_model_handle model,
    const uint32_t *prompt,
    size_t prompt_len,
    size_t max_new_tokens,
    const uint32_t *stop_tokens,
    size_t stop_len,
    uint32_t *out_tokens,
    size_t capacity,
    size_t *out_len
);
rx_status_t rx_model_free(rx_model_handle handle);

/* Bidirectional Encoder Models (`BertModel`: BERT & nomic-bert SafeTensors & GGUF) */
rx_status_t rx_bert_load_safetensors(const char *dir_path, rx_device_t device, rx_bert_handle *out_handle);
rx_status_t rx_bert_load_gguf(const char *gguf_path, rx_device_t device, rx_bert_handle *out_handle);
rx_status_t rx_bert_embedding_dim(rx_bert_handle handle, size_t *out_dim);
rx_status_t rx_bert_forward(
    rx_bert_handle handle,
    const uint32_t *tokens,
    size_t tokens_len,
    rx_array_handle *out_hidden
);
rx_status_t rx_bert_embed(
    rx_bert_handle handle,
    const uint32_t *tokens,
    size_t tokens_len,
    rx_pooling_t pooling,
    size_t truncate_dim,
    bool normalize,
    rx_array_handle *out_embedding
);
rx_status_t rx_bert_free(rx_bert_handle handle);

#ifdef __cplusplus
}
#endif

#endif /* RUSTMLX_H */
