# `rustmlx serve`: KV persistence & context management

Code: `crates/rustmlx/src/serve/{slot_store,disk_cache,ctx_shift}.rs`,
`crates/rustmlx/src/kvcache/{persist,shift}.rs`. Tests: `crates/rustmlx/tests/serve_persist/`.

## Slot save / restore / erase (`--slot-save-path DIR`, llama.cpp API)

| Request | Body | Reply |
|---|---|---|
| `POST /slots/{id}?action=save` | `{"filename": "f.bin"}` | `{id_slot, filename, n_saved, n_written, timings: {save_ms}}` |
| `POST /slots/{id}?action=restore` | `{"filename": "f.bin"}` | `{id_slot, filename, n_restored, n_read, timings: {restore_ms}}` |
| `POST /slots/{id}?action=erase` | – | `{id_slot, n_erased}` (in-memory KV only; files are kept) |

- `filename` is one plain path component (no `/`, `\`, `..`, leading `.`, `:` or control
  characters; 400 otherwise); 404 for a missing file, 409 if the slot is processing a request,
  501 without `--slot-save-path`.
- Saved: the slot's token ids, its full KV cache (K/V rows exactly as stored, i.e. bf16/f16/f32
  or packed `--kv-quant` rows), recurrent / conv / Qwen4 indexer / MLA states, and the MTP
  state (Qwen4, DeepSeek2 / GLM, GLM-5). A restored slot is a bit-exact replica: a later request whose prompt extends the
  restored tokens reuses them (hybrid models also get an anchor at the restored boundary), and
  greedy output equals a cold prefill.
- Not supported: `--kv-window` caches.

## Persistent prompt cache (`--cache-disk DIR`)

`--cache-disk-max-size BYTES` (K/M/G suffixes; default 0 = unbounded, LRU deletion by last use)
and `--cache-disk-min-tokens N` (default 1024). Write-through: prefix entries published to the
in-RAM prefix cache (system/shared anchors, completed prompts) are written to `DIR` in a
background thread when they are at least N tokens long and extend the prefix already on disk by
at least N tokens (a shared system prompt is written once, not once per document; a longer
stateless entry replaces the shorter one it extends). On startup the directory is indexed;
a request whose prompt matches a disk entry better than the slot and RAM caches loads it instead
of prefilling (stateless models: any common prefix, also when the entry carries MTP state, which
is cut to the hit and completed by re-running its last tokens; recurrent models: the exact entry). Files of
other models/configurations in the same directory are ignored, never deleted. Pending writes
finish on clean shutdown; a kill right after a request may lose its entry. Disabled where
prefix reuse is (`--kv-window`, dynamic NTK RoPE).

## File format and fingerprint

`"RMXKVST\0"`, `u32` version (1), kind (`slot`, `prompt`, `prompt-exact`), fingerprint, token
ids, tagged sections (`kv`, and `mtp` / `mtp_ds2` / `mtp_glm5` for the Qwen4 / DeepSeek2-GLM /
GLM-5 MTP state; a reader refuses unknown tags), trailing 64-bit checksum
(corrupt or truncated files are refused). The fingerprint covers the architecture family, layer
count, hidden / head / KV-head / head dims, FFN size, vocab, RoPE theta, activation dtype, KV
quantisation, KV store dtype, KV window, the model's own sliding window (Mistral / Mixtral v0.1, when
set), the LoRA adapter config, a digest of the residual
steering (control vectors; none = no steering), and the model identity (CLI: canonical path +
size + mtime of the GGUF or of each file of a model directory, plus each startup adapter's with
its scale; the multi-model router sets it the same way per model). Any difference refuses the
restore (400, naming the differing fields). Files written before the steering digest was added
no longer match (cache misses).

## Context shift (`--context-shift`, `--keep N`; default off)

When a decoding slot reaches `--ctx-size`, the tokens after the first `N` (`--keep`, default 0,
`-1` = the whole prompt) are halved: the oldest half is discarded and the cached keys of the
rest are re-rotated by `-n_discard` positions (no recompute). With it on, `max_tokens` is not
capped at `ctx_size - prompt`, and a prompt of `ctx_size` tokens or more is truncated to its
first `N` tokens plus a tail (llama.cpp's block erase) instead of refused (every generation
endpoint: `/v1/chat/completions`, `/v1/completions`, `/completion`, `/v1/responses`,
`/v1/messages`, `/api/chat`, `/api/generate`). A shifted slot is cut back to `N` rows before any later
reuse, save or prefix publication (its later rows no longer equal a fresh prefill).
Supported: stateless standard-RoPE models (no / linear / Llama-3 / YaRN scaling) with an
unquantised full cache. Refused at startup: hybrid/recurrent, Qwen4, Llama 4, Inkling 2,
Muse, Gemma 4, DeepSeek2/GLM (MLA), gpt-oss (sliding-window layers), Mistral / Mixtral with an active `sliding_window`, per-layer
attention layouts, attention temperature scaling, dynamic NTK, `--kv-window`, `--kv-quant`.

## Separate K / V cache types (`-ctk` / `-ctv`): not implemented

K and V share one store dtype and one quantisation throughout: `operand_ok` requires
`v.dtype() == k.dtype()`, and every KV attention kernel (`kv_scores*`, `kv_pv*`, flash KV, the
T1 Q8 FlashDecode, `kv_dequantize`) is instantiated per single `(activation, kv)` dtype pair.
Mixed K/V would need a per-operand quant/dtype in `KvCacheConfig`, separate store rows in
`append_kv_raw`, and new mixed-operand kernel instantiations; use `--kv-dtype` / `--kv-quant`.
