# `rustmlx serve`: multi-model router

One process serves several models on one port. A single GPU coordinator thread steps every loaded
model; each model keeps its own slots, KV caches, queue and chat template. Code:
`crates/rustmlx/src/serve/{router,router_serve,coordinator,loader,config}.rs`,
`serve/router/handle.rs`. Tests: `crates/rustmlx/tests/serve_router/`,
`crates/rustmlx/tests/serve_router_config.rs`. The single-model server is described in
[SERVE_REFERENCE.md](SERVE_REFERENCE.md).

## Starting the router

```sh
# Several models from the command line (shared flags apply to every model)
rustmlx serve -m chat=./Qwen3-8B-Q4_K_M.gguf -m small=./Qwen3-0.6B-Q8_0.gguf --memory-budget 48G --metrics

# Per-model settings from a JSON file
rustmlx serve --models-config models.json --port 8090
```

The router runs when `-m` / `--model` is given as `ALIAS=PATH`, or more than once (a positional
model path counts as one more). Without `ALIAS=`, the alias is the file stem with any
`-00001-of-0000N` suffix removed. Duplicate aliases are refused. A single `-m ALIAS=PATH` runs the
router in single-model compatibility mode (`-m ALIAS=PATH,mmproj=PATH` gives that model image input): requests without `"model"`, or naming an unknown model,
go to that model.

**With several `-m`:** every model gets a copy of the shared flags (`--slots N`, `--ctx-size`,
`--prefill-chunk`, `--profile`, `--coop-prefill-chunk`, `--max-tokens`, chat-template flags,
`--reasoning-format`, `--kv-*`, `--mtp`, `--spec-ngram*`, `--draft-max/-min/-p-min`, `--lora*`,
`--slot-save-path`, `--cache-disk*`, `--context-shift`, `--keep`, `--attn`, `--matmul`,
`--f32-residual`, `--exact`, `--cpu`). `--slot-save-path DIR` and `--cache-disk DIR` become
`DIR/<alias>` per model. Refused at startup (also with a single `-m ALIAS=PATH`), because they have
no per-model form: `--draft-model` (use `draft_model` in a `--models-config` file), `--mmproj`
(use `-m ALIAS=PATH,mmproj=PATH`), `--image-min-tokens` / `--image-max-tokens` (use the
`--models-config` fields), `--alias`,
`--control-vector*` (including `--control-vector-layer-range`), and the single-model sizing
presets `--low-mem` and `--slots auto` (give `--slots N`, or per-model fields in a config file).

**With `--models-config FILE`:** the file defines everything; on the command line only `--host`,
`--port`, `--api-key`, `--metrics`, `--memory-budget` and the process-wide loading flags `--prefetch` and `--no-mmap` override it. Any other flag, and a model
path, is refused at startup with an error naming the flag and the file field to set instead
(e.g. `--ctx-size` -> `"ctx_size"`), or saying it has no file equivalent.

Every model with `preload: true` (the default) is loaded before the port accepts requests; startup
fails if their estimates together exceed the memory budget. Models default to `ExecMode::Fast`
(`"exact": true` or `--exact` for T2).

## `--models-config` JSON

```json
{
  "host": "127.0.0.1", "port": 8080, "api_key": null, "metrics": true,
  "memory_budget": "48G", "default_model": "chat", "auto_load": false,
  "defaults": { "ctx_size": 8192, "prefill_chunk": 512, "max_queue_depth": 32 },
  "models": [
    { "alias": "chat", "path": "/models/a.gguf", "slots": 4, "weight": 3, "pinned": true },
    { "alias": "embed", "path": "/models/b.gguf", "slots": 1, "preload": false,
      "lora": ["/adapters/x", { "path": "/adapters/y", "scale": 0.5 }] }
  ]
}
```

Top level: `host`, `port`, `api_key`, `metrics` (default false), `default_model` (used when a
request names no model), `auto_load` (default false), `memory_budget` (bytes, or a string with a
`K`/`M`/`G`/`T` binary suffix), `defaults` (model fields applied to every entry first) and `models`
(required, non-empty).

| Model field | Default | Meaning |
|---|---|---|
| `path` | *(required)* | `.gguf` (first shard of a split file) or safetensors directory |
| `alias` | file stem | Name used in `"model"` and `?model=` |
| `slots`, `ctx_size`, `prefill_chunk`, `coop_prefill_chunk`, `max_tokens`, `profile` | as `serve` (`2`, `32768`, `2048`, none, `512`, `auto`) | Same as the CLI flags (`slots` is an integer; `auto` is not accepted) |
| `max_queue_depth` | `64` | Queued requests (generation + embed + rerank) before `429`; `0` = unbounded |
| `weight` | `1` | Deficit weighted round-robin share (values below 1 become 1) |
| `pinned` | `false` | Never evicted |
| `preload` | `true` | Load at startup |
| `auto_load` | router's `auto_load` | Load on the first request instead of answering `503` |
| `jinja`, `chat_template`, `chat_template_kwargs`, `reasoning_format` | as `serve` | Chat rendering (`reasoning_format`: `deepseek`, `auto` or `none`) |
| `kv_dtype`, `kv_quant`, `kv_window`, `kv_sinks`, `attn`, `matmul`, `f32_residual` | as `serve` | KV cache and kernels (`attn`: `exact`/`flash`; `matmul`: `exact`/`split-k`) |
| `exact`, `cpu` | `false`, `false` | `exact: true` selects `ExecMode::Exact`; `cpu: true` runs on the CPU reference (implies exact) |
| `mtp_draft_k`, `draft_model` | `3`, none | Qwen4 MTP depth; same-vocab draft model path |
| `mmproj`, `image_min_tokens`, `image_max_tokens` | none | Vision projector GGUF for this model (image input; [VISION.md](VISION.md)) and its per-image token budget; the limits need `mmproj` when set on the model itself (limits under `defaults` are ignored by models without one); `mmproj` is refused under `defaults`. A model with a projector is accounted for all shards of the projector file plus the projector-row budget (256 MiB: the most the media store keeps idle for reuse, counted in full; rows held by in-flight requests may briefly exceed it). The budget caps idle cached rows only. It was 128 MiB before, so each vision model's charge is 128 MiB higher than in earlier builds, both in the pre-load estimate and after loading; a missing projector file is an error, not a zero |
| `lora` | none | Adapter paths, or `{"path", "scale"}` objects, loaded with ids `0, 1, ..` |

Not settable in the file: KV persistence (`--slot-save-path`, `--cache-disk*`, `--context-shift`,
`--keep`), control vectors, n-gram / draft-length tuning, `--lora-init-without-apply` and
`--low-mem`.

## Memory budget, loading and eviction

`--memory-budget BYTES` (or `memory_budget`) bounds resident plus loading models. The default is the
usable memory (the smaller of the recommended working set and physical RAM minus
`max(16 GiB, RAM / 5)`) less a 4 GiB activation reserve. Before a load, the router estimates the
model from file headers without mapping weights: the weight files (all shards, plus the draft
model) plus `slots` × the KV of `ctx_size` tokens (GGUF: layer and KV-head geometry from the header,
MLA latent size included). Once loaded, a model reserves `weights + slots × KV(ctx_size)`.

| Request | Reply |
|---|---|
| `POST /models/load` (`/v1/models/load`) `{"model": "alias"}` | `200 {"status":"loaded","model","memory_bytes"}`; `404 model_not_found`; `507 insufficient_memory` if the model exceeds the budget alone or cannot fit after evicting every unpinned model; `500` if loading fails (the model is then `unhealthy`) |
| `POST /models/unload` (`/v1/models/unload`) `{"model": "alias"}` | Drains the model (no new jobs; queued ones are answered), then drops its weights and KV: `200 {"status":"unloaded","model"}`; `409 conflict_error` while it is loading |

When a load does not fit, ready unpinned models loaded from a path are evicted, idle ones first, then
least recently used, until it fits. A request for a model that is not loaded gets
`503 model_not_loaded` unless `auto_load` is on (then it loads, evicting as above); a request for a
loading model waits up to 300 s; draining and unhealthy models answer `503`. Model states:
`unloaded`, `loading`, `ready`, `draining`, `unhealthy`. A panic or fatal error while stepping one
model marks it `unhealthy`, fails its active and queued requests with `503` and drops its weights;
the other models keep serving. `POST /models/load` on an unhealthy model reloads it.

## Scheduling and backpressure

Each coordinator cycle runs a decode pass and then a prefill pass, each choosing among models by
deficit weighted round-robin on `weight`. In the prefill pass the chosen model runs at most one
embedding job, one rerank job and one prefill chunk. Each model's queue holds at most
`max_queue_depth` jobs (CLI `-m` models: 64); a full queue answers `429` (`rate_limit_error`, "model
request queue is full") for that model only, with `Retry-After: 1` (OpenAI-, Anthropic- and
Ollama-format errors alike). Too many open connections get
`503 server_busy`.

## Selecting a model

| Endpoint | Selection |
|---|---|
| POST endpoints (`/v1/chat/completions`, `/v1/completions`, `/completion`, `/v1/responses`, `/v1/messages`, `/v1/embeddings`, `/v1/rerank`, `/tokenize`, `/detokenize`, `/apply-template`, `/api/chat`, `/api/generate`, `/api/embed`, ...) | `"model"` in the JSON body |
| `GET /props`, `GET`/`POST /lora-adapters`, `POST /slots/{id}?action=...` | `?model=ALIAS` (form-decoded: `%XX`, `+`) |
| `GET /slots` | All models' slots, each with `"model"`; `?model=ALIAS` filters |

Resolution: the exact alias; with no model given, `default_model`, else the only model; otherwise
`400` (missing `"model"`) or `404 model_not_found`.

## Telemetry

- `GET /v1/models` (`/models`): one entry per configured model, loaded or not, with a `rustmlx`
  object: `state`, `healthy`, `pinned`, `weight`, `queue_depth`, `active_slots`, `total_slots`,
  `memory_bytes`, `ttft_avg_ms`, `ttft_last_ms`, `prompt_tok_s`, `decode_tok_s`, and `error` when
  unhealthy. `GET /api/tags` lists every model; `GET /api/ps` the ready and draining ones.
- `GET /health`: `200 {"status":"ok"}` when a model is ready or none is unhealthy, else `503`; adds
  `models_ready`, `models_unhealthy`, `models_total`.
- `GET /metrics` (`--metrics`, else `501`): `rustmlx:router_memory_used_bytes`,
  `rustmlx:router_memory_budget_bytes`, and per model `rustmlx:model_<name>{model="alias"}` for
  `queue_depth`, `active_slots`, `ttft_seconds_sum`, `ttft_seconds_count`, `ttft_last_ms`,
  `prompt_tokens_seconds`, `predicted_tokens_seconds`, `prompt_tokens_total`,
  `tokens_predicted_total`, `memory_bytes`, `healthy` (also labelled `state`),
  `requests_rejected_429_total` and `failures_total`. With exactly one configured model, loaded,
  the single-model unlabelled `rustmlx:` / `llamacpp:` series come first.

## Persisted KV per model

Slot files and the `--cache-disk` prompt cache are keyed per model: the router sets the
persistence identity from the model file and its startup adapters (in-memory Rust API models: their
alias), so two models of the same shape sharing a directory never reuse each other's KV. See
[SERVE_PERSISTENCE.md](SERVE_PERSISTENCE.md).
