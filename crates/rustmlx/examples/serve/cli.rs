//! `rustmlx serve` help text and small argument / path helpers.

use std::path::Path;

pub const HELP: &str = "\
rustmlx serve — zero-crate OpenAI-compatible multi-slot HTTP server (safetensors dir or .gguf)

usage:
  rustmlx serve [OPTIONS] [--] <model-dir-or.gguf>
  rustmlx serve -m <model-dir-or.gguf> [OPTIONS]

server & slot options:
  -m, --model PATH                 Model safetensors directory or .gguf file (repeatable as alias=PATH for multi-model router)
  --models-config FILE             Multi-model router JSON config (per-model slots, ctx, prefill_chunk, weight, pinned, preload)
  --memory-budget BYTES            Total unified memory budget for multi-model router (e.g. 48G)
  --host ADDR                      Bind address (default: 127.0.0.1)
  -p, --port PORT                  Bind TCP port (default: 8080; 0 = ephemeral)
  -np, --slots N|auto              Concurrent KV cache slots sharing the loaded model (default: 2;
                                   auto = min of RAM, split-K (32 / (1 + mtp_k)) and batch caps)
  -c, --ctx-size N                 Max context tokens (prompt + completion) per slot (default: 32768)
  --prefill-chunk N                Prompt tokens processed per cooperative slot tick (default: 2048)
  --profile auto|interactive|batch Cooperative prefill sizing profile (default: auto)
  --coop-prefill-chunk N           Pin cooperative prefill chunk cap while sibling slots decode (overrides --profile)
  --max-tokens N                   Default max_tokens when omitted in request JSON (default: 512)
  --alias NAME                     Model ID served in /v1/models and responses (default: file stem)
  --api-key KEY                    Optional Bearer API key required on HTTP requests
  --reasoning-format deepseek|none Split <think>...</think> into reasoning_content (default: deepseek)
  --jinja / --no-jinja             Render GGUF/HF Jinja chat_template (default: --jinja on)
  --metrics                        Expose Prometheus GET /metrics (default: off)
  --chat-template NAME_OR_JINJA    Override chat template (preset name or inline Jinja2 string)
  --chat-template-file PATH        Load override Jinja2 chat template from file
  --chat-template-kwargs JSON      Default JSON object kwargs passed to Jinja2 chat template

adapter, attention & KV cache options:
  --lora PATH[,PATH...]            Load LoRA adapters (PEFT dir or llama.cpp GGUF; ids 0,1,.. in
                                   order; repeatable; --adapter is an alias). Requests pick a set
                                   with a `lora` field; see docs/CLI_REFERENCE.md
  --lora-scaled PATH:SCALE[,...]   Load a LoRA adapter with a global default scale
  --lora-init-without-apply        Load all adapters with global scale 0
  --control-vector FILE            Add a llama.cpp GGUF control vector (repeatable)
  --control-vector-scaled FILE:S   Add a control vector scaled by S
  --control-vector-layer-range A B Apply control vectors to layers A..=B only (needs --control-vector*)
  --attn exact|flash               Attention kernel (default: exact; use flash for long context)
  --matmul exact|split-k           Dense matmul schedule (default: exact)
  --kv-dtype default|bf16|f16|f32  KV cache store dtype (default: bf16 on f32/GGUF models)
  --kv-quant none|q8|q4            Group-64 affine KV quantisation (default: none)
  --kv-window N                    Sliding-window ring KV capacity >= 1 (default: full history)
  --kv-sinks S                     Pinned initial sink tokens >= 0 (requires --kv-window)
  --slot-save-path DIR             Enable POST /slots/{id}?action=save|restore|erase (files in DIR)
  --cache-disk DIR                 Persistent prompt cache across restarts (prefix KV files in DIR)
  --cache-disk-max-size BYTES      LRU bound of --cache-disk (K/M/G suffixes; default 0 = unbounded)
  --cache-disk-min-tokens N        Smallest prefix written to --cache-disk (default: 1024)
  --context-shift                  On reaching ctx-size, drop half of the non-kept tokens and continue (default: off)
  --keep N                         Prompt tokens kept by --context-shift (default: 0; -1 = whole prompt)
  --mtp[=K]                        MTP speculative draft depth for Qwen4 / DeepSeek2 / GLM / GLM-5 heads
                                   (default: 3; --no-mtp or --mtp 0 disables and skips loading the head)
  --mmproj PATH                    Vision projector GGUF (qwen3vl_merger for Qwen4, gemma4v for Gemma 4,
                                   muse-glimmer-1.5 for Muse Glimmer 1.5, pixtral for Mistral Small 4):
                                   image input via OpenAI image_url data: URIs (docs/VISION.md);
                                   with several models: -m ALIAS=PATH,mmproj=PATH
  --image-min-tokens N / --image-max-tokens N  Token budget per image (default: the projector's)
  -md, --draft-model PATH          Draft model (.gguf or dir, same vocab, attention-only) for speculative decoding
                                   (lossless; disables --mtp; refused for hybrid/recurrent targets)
  --draft-max N                    Max draft tokens per verify step (1..=16, default: 4; alias --spec-draft-n-max)
  --draft-min N                    Skip speculation when the draft is shorter than N (default: 0)
  --draft-p-min P                  Stop drafting when the draft's top-token probability < P (default: 0.75)
  --spec-ngram / --no-spec-ngram   N-gram prompt lookup: default single-slot decode only; --spec-ngram also
                                   enables it in the batched decode path; --no-spec-ngram disables it
  --spec-ngram-n-min N             Shortest n-gram suffix matched (default: 2)
  --spec-ngram-n-max N             Longest n-gram suffix matched (default: 4)
  --spec-ngram-draft-max N         Max tokens proposed per n-gram match (1..=16, default: 3)
  --low-mem                        Low-memory preset (256 MiB pool cap, 512 prefill chunk, flash + q8 KV where supported)
  --f32-residual                   F32 residual stream on F16/BF16 GGUF files
  --prefetch                       Read each GGUF's weights into the page cache in the background at load
                                   (sequential readahead; a cold first request otherwise pages weights in on demand)
  --no-mmap                        Read weight files into memory instead of mapping them (the file's size in
                                   anonymous memory, nothing read from the file after loading): for a network or
                                   removable volume, where a vanishing mapped file raises SIGBUS
  --exact, --t2                    Tier T2 pure-FMA bit-exact mode (0-ULP GPU == CPU; typically 2-3x slower on GEMMs)
  --cpu                            Run on pure-Rust CPU reference stream (implies --exact)
  -h, --help                       Print this help and exit

endpoints:
  GET  /health, /v1/models, /props, /slots
  GET/POST /lora-adapters         List / set global LoRA scales ([{id, scale}])
  POST /v1/chat/completions        OpenAI chat (SSE/JSON, response_format, grammar, tools in 8 call formats)
  POST /v1/completions, /completion Raw text completions (SSE/JSON, grammar, extended samplers)
  POST /v1/embeddings, /v1/rerank  Causal embeddings (Last/Mean, Matryoshka, base64) & reranking
  POST /v1/messages                Anthropic Messages API (+ /v1/messages/count_tokens)
  GET  /api/version, /api/tags, /api/ps  Ollama discovery shim
  POST /api/chat, /api/generate, /api/embed  Ollama NDJSON/JSON chat, generate, and embeddings
  POST /slots/{id}?action=save|restore|erase  Slot KV persistence (needs --slot-save-path)

example:
  rustmlx serve --port 8090 --slots 2 --ctx-size 32768 --alias qwen4-35b model.gguf";

pub fn default_alias(path: &Path) -> String {
    let raw = path
        .file_stem()
        .or_else(|| path.file_name())
        .and_then(|s| s.to_str())
        .unwrap_or("rustmlx");
    // Strip trailing `-00001-of-00002` multi-shard suffix when present.
    if let Some(pos) = raw.find("-00001-of-") {
        raw[..pos].to_string()
    } else {
        raw.to_string()
    }
}

/// `123`, `64K`, `512M`, `20G` (binary multiples) as bytes.
pub fn parse_bytes(s: &str) -> Option<u64> {
    let s = s.trim();
    let (num, mul) = match s.char_indices().last()? {
        (i, 'k' | 'K') => (&s[..i], 1u64 << 10),
        (i, 'm' | 'M') => (&s[..i], 1 << 20),
        (i, 'g' | 'G') => (&s[..i], 1 << 30),
        (i, 't' | 'T') => (&s[..i], 1 << 40),
        _ => (s, 1),
    };
    num.trim().parse::<u64>().ok()?.checked_mul(mul)
}

/// Whether the PEFT adapter directory `dir` declares `modules_to_save`.
pub fn has_modules_to_save(dir: &str) -> bool {
    std::fs::read(std::path::Path::new(dir).join(rustmlx::lora::CONFIG_FILE))
        .ok()
        .and_then(|b| rustmlx::json::parse_bytes(&b).ok())
        .and_then(|j| j.get("modules_to_save").and_then(|m| m.as_array().map(|a| !a.is_empty())))
        .unwrap_or(false)
}
