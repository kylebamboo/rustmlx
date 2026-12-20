//! Text generation with a Llama-family model directory (config.json, tokenizer.json,
//! *.safetensors; dense or MLX-quantised). Greedy by default; `--temperature T` (> 0) samples
//! (docs/FP_CONTRACT.md "Sampling"), with optional `--top-k K`, `--top-p P` and `--seed N`
//! (default 0). The same seed gives the same text on every run and on `--cpu`.
//!
//! cargo run --release -p rustmlx --example generate -- [--cpu] [--raw] [--add-special] [--temperature T] [--top-k K] [--top-p P] [--seed N] [--adapter DIR] [--attn exact|flash] [--] <model-dir> "<prompt>" [max-tokens]
//!
//! By default the prompt is wrapped in a user turn of the model's chat format (ChatML for
//! Qwen, header tokens for Llama 3 / Llama 4, or DeepSeek-R1-Distill `<｜User｜>`/`<｜Assistant｜>` +
//! `<think>\n`, chosen by which special tokens the tokenizer has);
//! `--raw` feeds it as is; `--add-special` applies the tokenizer's BOS/EOS rules (as the GGUF reference's
//! simple example does, e.g. a GGUF with `add_eos_token`). The model is a directory or a `.gguf`
//! file. Arguments after `--` are never read as flags. `--adapter DIR` applies a LoRA adapter
//! saved in PEFT's layout (e.g. by the `lora_train` example). `--attn flash` selects the opt-in
//! flash attention (docs/FP_CONTRACT.md, "Flash attention (opt-in)"): a different numerical
//! definition from the default `exact` attention, so its text may differ.
//!
//! KV cache modes (docs/inference.md "Long context"; each mode other than the default is a
//! different model, docs/FP_CONTRACT.md "KV cache modes"): `--kv-window N` keeps the last N
//! positions visible (plus `--kv-sinks S` first positions), in bounded memory; `--kv-quant q8`
//! stores keys and values 8-bit (`q4`: an experiment; `none`, the default: unquantised);
//! `--kv-dtype bf16|f16|f32` is the K/V store of an f32-activation model (GGUF): bf16 by default
//! (docs/FP_CONTRACT_KV_DTYPE.md; `f32` restores the f32 cache; a 16-bit store not with
//! `--kv-quant`); `--prefill-chunk N` feeds long prompts N tokens at a time (bounded activation
//! memory). Before generating, the peak KV memory for the prompt plus max-tokens is estimated,
//! and a context that would not fit is refused.

use rustmlx::kvcache::KvCacheConfig;
use rustmlx::nn::LlamaModel;
use rustmlx::random::{
    DryBreakers, Key, SamplerChainParams, SamplerState, dry_breakers_from_tokenizer,
};
use rustmlx::tokenizer::Tokenizer;
use rustmlx::{Device, Result};
use std::io::Write;
use std::time::Instant;

#[allow(dead_code)]
fn main() -> Result<()> {
    run_cli(std::env::args().skip(1).collect())
}

const HELP: &str = "\
rustmlx generate — chat and raw text generation (safetensors dir or .gguf, GPU == CPU bit-exact)

usage:
  rustmlx generate [OPTIONS] [--] <model-dir-or.gguf> <prompt> [max-tokens=64]

sampling & prompt options:
  --temperature, --temp T          Sampling temperature >= 0 (default: 0.0 = greedy argmax)
  --top-k K                        Keep top K logits when temperature > 0 (default: 0 = disabled)
  --top-p P                        Nucleus cumulative probability in [0, 1] (default: 1.0 = disabled)
  --min-p P                        Minimum probability relative to top choice in [0, 1] (default: 0.0 = disabled)
  --top-n-sigma N                  Drop logits more than N std devs below max (default: -1.0 = disabled)
  --typical, --typical-p P         Locally typical sampling mass in (0, 1] (default: 1.0 = disabled)
  --xtc-probability P              XTC coin-flip probability in [0, 1] (default: 0.0 = disabled)
  --xtc-threshold T                XTC probability threshold in [0, 1]; > 0.5 disables XTC (default: 0.1)
  --repeat-penalty P               Multiplicative repetition penalty > 0 (default: 1.0 = disabled)
  --repeat-last-n N                History window for penalties (-1 = full, 0 = off; default: 64)
  --frequency-penalty, --freq-penalty P  Additive per-occurrence penalty (default: 0.0)
  --presence-penalty, --pres-penalty P   Additive flat presence penalty (default: 0.0)
  --dry-multiplier M               DRY n-gram repetition penalty multiplier >= 0 (default: 0.0 = disabled)
  --dry-base B                     DRY exponential base >= 1.0 (default: 1.75)
  --dry-allowed-length N           Unpenalized n-gram repeat length (default: 2)
  --dry-penalty-last-n N           History window for DRY (-1 = full, 0 = off; default: -1)
  --dry-sequence-breaker STR       Add DRY sequence breaker (repeatable; --no-dry-breakers clears defaults)
  --mirostat 0|2                   Mirostat mode: 0 = off, 2 = Mirostat v2 (default: 0; v1 is unsupported)
  --mirostat-ent, --mirostat-tau T Mirostat v2 target surprise tau > 0 (default: 5.0)
  --mirostat-lr, --mirostat-eta E  Mirostat v2 learning rate eta >= 0 (default: 0.1)
  --seed N                         Philox-4x32-10 PRNG seed for reproducible sampling (default: 0)
  --jinja / --no-jinja             Render GGUF/HF Jinja2 chat_template (default: --jinja on)
  --chat-template NAME_OR_JINJA    Override chat template (preset name or inline Jinja2 string)
  --chat-template-file PATH        Load override Jinja2 chat template from file
  --chat-template-kwargs JSON      Extra JSON object kwargs passed to Jinja2 chat template
  --system PROMPT                  Optional system message prepended in chat mode
  --mmproj PATH                    Vision projector GGUF (Qwen4: qwen3vl_merger, Gemma 4: gemma4v, Muse Glimmer 1.5: muse-glimmer-1.5, Mistral Small 4: pixtral)
  --image FILE                     Image for the prompt (repeatable; JPEG/PNG/GIF/BMP/WebP; needs --mmproj):
                                   each image goes before the prompt text, as the reference CLI does
  --raw                            Skip automatic chat template wrapping
  --add-special                    Prepend configured BOS/special tokens (requires --raw)

adapter, attention & long-context KV options:
  --adapter DIR                    Attach a PEFT / Unsloth / rustmlx LoRA adapter directory
  --attn exact|flash               Attention kernel (default: exact; use flash above ~4k-8k tokens)
  --matmul exact|split-k           Dense matmul kernel (default: exact; split-k uses 256-elem segments)
  --kv-dtype default|bf16|f16|f32  KV store dtype (default: bf16 on f32/GGUF models, else activation dtype)
  --kv-quant none|q8|q4            Group-64 affine KV quantisation (default: none; q8 pairs with flash)
  --kv-window N                    Sliding-window ring KV cache capacity >= 1 (default: full history)
  --kv-sinks S                     Pinned initial sink tokens >= 0 (requires --kv-window; typically 4)
  --prefill-chunk N                Split prompt prefill into N-token chunks (default: unchunked; 512 if windowed)
  --mtp[=K], --mtp K               MTP lossless speculative decoding (Qwen4, DeepSeek2 / GLM, GLM-5; K=1..3;
                                   0 disables; the DeepSeek2 / GLM / GLM-5 head is loaded only with K > 0;
                                   K > 0 is refused with --adapter or --draft-model)
  --draft-model PATH               Draft model (.gguf or dir, same vocab, attention-only) for speculative decoding
                                   (full sampler chain; same tokens as without it for a given --seed)
  --draft-k K                      Max draft tokens per speculative step (1..=7, default: 4)
  --low-mem                        Low-memory preset (256 MiB pool cap, 512 prefill chunk, flash + q8 KV where supported)
  --f32-residual                   F32 residual stream on F16/BF16 GGUF files (zero-copy 16-bit weights)
  --prefetch                       Read the GGUF weight files into the page cache in the background before use
                                   (sequential readahead; a cold first token otherwise pages weights in on demand)
  --no-mmap                        Read weight files into memory instead of mapping them (the file's size in
                                   anonymous memory, nothing read from the file after loading): for a network or
                                   removable volume, where a vanishing mapped file raises SIGBUS
  --exact, --t2                    Tier T2 pure-FMA bit-exact mode (0-ULP GPU == CPU; typically 2-3x slower on GEMMs)
  --cpu                            Run on pure-Rust CPU reference stream (implies --exact)
  -h, --help                       Print this help and exit

examples:
  rustmlx generate model.gguf \"What is the capital of France?\" 256
  rustmlx generate --adapter ./my-adapter --temp 0.7 --top-p 0.9 --seed 42 model.gguf \"Hello!\" 256
  rustmlx generate --attn flash --kv-quant q8 --prefill-chunk 2048 model.gguf \"$(cat doc.txt)\" 256";

pub fn run_cli(raw_args: Vec<String>) -> Result<()> {
    let usage = || -> ! {
        eprintln!(
            "usage: generate [--cpu] [--raw] [--add-special] [--temperature T] [--top-k K] [--top-p P] [--seed N] [--adapter DIR] [--attn exact|flash] [--kv-window N] [--kv-sinks S] [--kv-quant none|q8] [--kv-dtype bf16|f16|f32|default] [--prefill-chunk N] [--] <model-dir> <prompt> [max-tokens]\nRun `rustmlx generate --help` for full option details."
        );
        std::process::exit(2)
    };
    let (mut flags, mut pos) = (vec![], vec![]);
    let mut params = SamplerChainParams::default();
    let mut custom_breakers: Option<Vec<String>> = None;
    let mut seed = 0u64;
    let mut adapter: Option<String> = None;
    let mut kv = KvCacheConfig::default();
    let mut attn: Option<rustmlx::AttnImpl> = None;
    let mut matmul = rustmlx::MatmulImpl::Exact;
    let mut mtp_draft_k: Option<usize> = None;
    let mut draft_model_path: Option<String> = None;
    let mut draft_k: usize = 4;
    let mut use_jinja = true;
    let mut chat_template: Option<String> = None;
    let mut chat_template_kwargs: Option<String> = None;
    let mut system_prompt: Option<String> = None;
    let mut mmproj: Option<String> = None;
    let mut images: Vec<String> = Vec::new();
    let mut low_mem = false;
    let mut only_pos = false;
    let mut args = raw_args.into_iter().peekable();
    while let Some(a) = args.next() {
        if !only_pos && (a == "-h" || a == "--help") {
            println!("{HELP}");
            return Ok(());
        } else if only_pos || !a.starts_with("--") {
            pos.push(a);
        } else if a == "--" {
            only_pos = true;
        } else if a == "--cpu" || a == "--raw" || a == "--add-special" || a == "--f32-residual" || a == "--exact" || a == "--t2" || a == "--prefetch" || a == "--no-mmap" {
            flags.push(a);
        } else if a == "--low-mem" {
            low_mem = true;
        } else if a == "--mtp" {
            // `--mtp K` (a single digit 0..=3 as the next argument) or bare `--mtp` (default depth)
            mtp_draft_k = Some(match args.next_if(|v| matches!(v.as_str(), "0" | "1" | "2" | "3")) {
                Some(k) => k.parse().unwrap_or(rustmlx::qwen4::QWEN4_MTP_DEFAULT_K),
                None => rustmlx::qwen4::QWEN4_MTP_DEFAULT_K,
            });
        } else if a == "--no-mtp" {
            mtp_draft_k = Some(0);
        } else if a == "--jinja" {
            use_jinja = true;
        } else if a == "--no-jinja" {
            use_jinja = false;
        } else if a == "--no-dry-breakers" {
            custom_breakers = Some(Vec::new());
        } else {
            // valued flags: `--name value` or `--name=value`
            let (name, inline) = match a.split_once('=') {
                Some((n, v)) => (n.to_string(), Some(v.to_string())),
                None => (a.clone(), None),
            };
            let Some(value) = inline.or_else(|| args.next()) else {
                eprintln!("{name} needs a value");
                usage()
            };
            let bad = |what: &str| -> ! {
                eprintln!("{name}: expected {what}, got {value:?}");
                usage()
            };
            match name.as_str() {
                "--temperature" | "--temp" => params.temperature = value.parse().unwrap_or_else(|_| bad("a number")),
                "--top-k" => params.top_k = value.parse().unwrap_or_else(|_| bad("a non-negative integer")),
                "--top-p" => params.top_p = value.parse().unwrap_or_else(|_| bad("a number in [0, 1]")),
                "--min-p" => params.min_p = value.parse().unwrap_or_else(|_| bad("a number in [0, 1]")),
                "--top-n-sigma" => params.top_n_sigma = value.parse().unwrap_or_else(|_| bad("a number")),
                "--typical" | "--typical-p" => params.typical_p = value.parse().unwrap_or_else(|_| bad("a number in (0, 1]")),
                "--xtc-probability" => params.xtc_probability = value.parse().unwrap_or_else(|_| bad("a number in [0, 1]")),
                "--xtc-threshold" => params.xtc_threshold = value.parse().unwrap_or_else(|_| bad("a number in [0, 1]")),
                "--repeat-penalty" => params.repeat_penalty = value.parse().unwrap_or_else(|_| bad("a positive number")),
                "--repeat-last-n" => params.repeat_last_n = value.parse().unwrap_or_else(|_| bad("a 32-bit integer")),
                "--frequency-penalty" | "--freq-penalty" => params.frequency_penalty = value.parse().unwrap_or_else(|_| bad("a number")),
                "--presence-penalty" | "--pres-penalty" => params.presence_penalty = value.parse().unwrap_or_else(|_| bad("a number")),
                "--dry-multiplier" => params.dry_multiplier = value.parse().unwrap_or_else(|_| bad("a non-negative number")),
                "--dry-base" => params.dry_base = value.parse().unwrap_or_else(|_| bad("a number >= 1.0")),
                "--dry-allowed-length" => params.dry_allowed_length = value.parse().unwrap_or_else(|_| bad("a non-negative integer")),
                "--dry-penalty-last-n" => params.dry_penalty_last_n = value.parse().unwrap_or_else(|_| bad("a 32-bit integer")),
                "--dry-sequence-breaker" => custom_breakers.get_or_insert_with(Vec::new).push(value),
                "--mirostat" => params.mirostat = value.parse().unwrap_or_else(|_| bad("0 or 2")),
                "--mirostat-ent" | "--mirostat-tau" => params.mirostat_tau = value.parse().unwrap_or_else(|_| bad("a positive number")),
                "--mirostat-lr" | "--mirostat-eta" => params.mirostat_eta = value.parse().unwrap_or_else(|_| bad("a non-negative number")),
                "--seed" => seed = value.parse().unwrap_or_else(|_| bad("a non-negative integer")),
                "--adapter" => adapter = Some(value),
                "--kv-window" => kv.window = Some(value.parse().unwrap_or_else(|_| bad("a positive integer"))),
                "--kv-sinks" => kv.sinks = value.parse().unwrap_or_else(|_| bad("a non-negative integer")),
                "--prefill-chunk" => kv.prefill_chunk = Some(value.parse().unwrap_or_else(|_| bad("a positive integer"))),
                "--kv-quant" => {
                    kv.quant = rustmlx::kvcache::parse_kv_quant(&value).unwrap_or_else(|e| {
                        eprintln!("{name}: {e}");
                        usage()
                    })
                }
                "--kv-dtype" => {
                    kv.store_dtype = rustmlx::kvcache::parse_kv_dtype(&value).unwrap_or_else(|e| {
                        eprintln!("{name}: {e}");
                        usage()
                    })
                }
                "--attn" => attn = Some(value.parse().unwrap_or_else(|_| bad("exact or flash"))),
                "--matmul" => matmul = value.parse().unwrap_or_else(|_| bad("exact or split-k")),
                "--mtp" => mtp_draft_k = Some(value.parse().ok().filter(|k| *k <= 3).unwrap_or_else(|| bad("0, 1, 2, or 3"))),
                "--draft-model" => draft_model_path = Some(value),
                "--draft-k" => {
                    draft_k = value.parse().unwrap_or_else(|_| bad("an integer in 1..=7"));
                    if !(1..=rustmlx::spec::MAX_SPEC_DRAFT_K).contains(&draft_k) {
                        bad("an integer in 1..=7");
                    }
                }
                "--chat-template" => chat_template = Some(value),
                "--chat-template-file" => {
                    let s = std::fs::read_to_string(&value).map_err(|e| {
                        rustmlx::Error::Io(format!("read --chat-template-file {value}: {e}"))
                    })?;
                    chat_template = Some(s);
                }
                "--chat-template-kwargs" => chat_template_kwargs = Some(value),
                "--system" => system_prompt = Some(value),
                "--mmproj" => mmproj = Some(value),
                "--image" => images.push(value),
                _ => {
                    eprintln!("unknown flag {name}");
                    usage();
                }
            }
        }
    }
    if let Some(cb) = custom_breakers {
        params.dry_sequence_breakers = cb;
    }
    if let Err(e) = params.validate() {
        eprintln!("{e}");
        usage();
    }
    // MTP drafts with the base model's own head: refuse rather than silently drop it
    if mtp_draft_k.is_some_and(|k| k > 0) {
        if adapter.is_some() {
            eprintln!("--mtp cannot be combined with --adapter (MTP decoding does not run with a LoRA adapter); drop one of them");
            usage();
        }
        if draft_model_path.is_some() {
            eprintln!("--mtp cannot be combined with --draft-model (choose one speculative decoder)");
            usage();
        }
    }
    let (Some(dir), Some(prompt)) = (pos.first(), pos.get(1)) else { usage() };
    let max_new: usize = match pos.get(2) {
        None => 64,
        Some(s) => s.parse().unwrap_or_else(|_| {
            eprintln!("max-tokens must be a non-negative integer, got {s:?}");
            usage()
        }),
    };
    if pos.len() > 3 {
        usage();
    }
    let device = if flags.iter().any(|a| a == "--cpu") { Device::Cpu } else { Device::Gpu };
    let f32_residual = flags.iter().any(|a| a == "--f32-residual");
    rustmlx::set_prefetch_weight_files(flags.iter().any(|a| a == "--prefetch"));
    rustmlx::set_map_weight_files(!flags.iter().any(|a| a == "--no-mmap"));
    // MTP blocks are only loaded when `--mtp` will run (no draft model, no adapter: refused above).
    let skip_mtp = mtp_draft_k.is_none_or(|k| k == 0) || adapter.is_some() || draft_model_path.is_some();
    let dir = std::path::Path::new(dir.as_str());

    let t0 = Instant::now();
    // a model directory (safetensors + tokenizer.json) or a single .gguf file
    let (tok, mut model) = if dir.extension().is_some_and(|e| e == "gguf") {
        let g = rustmlx::gguf::Gguf::open(dir, device)?;
        g.check_arch()?;
        (Tokenizer::from_gguf(&g)?, g.load_model_with(rustmlx::gguf::GgufLoadOptions { f32_residual, skip_mtp })?)
    } else {
        if f32_residual {
            return Err(rustmlx::Error::Unsupported("--f32-residual applies to .gguf files only".into()));
        }
        (Tokenizer::from_file(dir.join("tokenizer.json"))?, LlamaModel::load(dir, device)?)
    };
    if let Some(a) = &adapter {
        rustmlx::lora::LoraAdapter::load_into(a, &mut model)?;
    }
    if low_mem {
        rustmlx::alloc::set_max_cached_bytes(256 << 20);
        kv.prefill_chunk = kv.prefill_chunk.or(Some(512));
        if attn.is_none() && model.low_mem_flash() {
            attn = Some(rustmlx::AttnImpl::Flash);
        }
        let prelim_attn = attn.unwrap_or(rustmlx::AttnImpl::Exact);
        if kv.quant.is_none()
            && kv.store_dtype.is_none()
            && !(prelim_attn == rustmlx::AttnImpl::Flash && kv.window.is_some())
        {
            let probe = KvCacheConfig {
                quant: Some(rustmlx::kvcache::KvQuant::Q8),
                ..kv
            };
            if model.new_cache_with(probe).is_ok() {
                kv.quant = Some(rustmlx::kvcache::KvQuant::Q8);
            }
        }
    }
    let resolved_attn = attn.unwrap_or(rustmlx::AttnImpl::Exact);
    model.attn_impl = resolved_attn;
    model.matmul_impl = matmul;
    let exact_t2 = device == Device::Cpu || flags.iter().any(|a| a == "--exact" || a == "--t2");
    model.exec_mode = if exact_t2 {
        rustmlx::ExecMode::Exact
    } else {
        rustmlx::ExecMode::Fast
    };
    eprintln!(
        "loaded in {:.2?} ({} layers, {:?}{}{})",
        t0.elapsed(),
        model.config.num_layers,
        device,
        if adapter.is_some() { ", with LoRA adapter" } else { "" },
        if resolved_attn == rustmlx::AttnImpl::Flash { ", flash attention" } else { "" }
    );
    let weight_bytes = model.weight_bytes();

    // image input: the projector, the images' placeholders before the prompt text
    let store = match &mmproj {
        Some(mm) => {
            let tm = Instant::now();
            let exec = model.exec_mode;
            let s = rustmlx::vision::attach(&mut model, &tok, std::path::Path::new(mm), exec, (None, None))?;
            eprintln!("loaded vision projector in {:.2?}", tm.elapsed());
            Some(s)
        }
        None if !images.is_empty() => return Err(rustmlx::Error::InvalidArgument("--image needs --mmproj".into())),
        None => None,
    };
    let mut pending = Vec::new();
    let marker = match store.as_ref().and_then(|s| s.config()) {
        Some(c) if !images.is_empty() => {
            c.kind.prompt_marker()
        }
        _ => String::new(),
    };
    let with_images = marker.repeat(images.len()) + prompt;
    let prompt: &str = &with_images;

    let is_raw = flags.iter().any(|a| a == "--raw");
    let add_special = flags.iter().any(|a| a == "--add-special");
    if add_special && !is_raw {
        eprintln!("--add-special needs --raw (a chat-wrapped prompt already has its special tokens)");
        std::process::exit(2);
    }
    let jinja_ids = if !is_raw && use_jinja {
        rustmlx::serve::chat::encode_cli_chat_prompt(
            &tok,
            model.qwen4.is_some(),
            system_prompt.as_deref(),
            prompt,
            chat_template.as_deref(),
            chat_template_kwargs.as_deref(),
        )?
    } else {
        None
    };
    let ids = if let Some(j_ids) = jinja_ids {
        j_ids
    } else {
        let text = if is_raw {
            prompt.to_string()
        } else if tok.token_to_id("<|im_start|>").is_some() {
            match system_prompt.as_deref() {
                Some(sys) => format!("<|im_start|>system\n{sys}<|im_end|>\n<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"),
                None => format!("<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"),
            }
        } else if tok.token_to_id("<｜User｜>").is_some() && tok.token_to_id("<｜Assistant｜>").is_some() {
            let bos = if tok.token_to_id("<｜begin▁of▁sentence｜>").is_some() { "<｜begin▁of▁sentence｜>" } else { "" };
            let think = if tok.token_to_id("<think>").is_some() { "<think>\n" } else { "" };
            let sys_part = system_prompt.as_deref().map_or_else(String::new, |s| format!("{s}\n"));
            format!("{bos}{sys_part}<｜User｜>{prompt}<｜Assistant｜>{think}")
        } else if tok.token_to_id("<|header_start|>").is_some() && tok.token_to_id("<|eot|>").is_some() {
            let bos = if tok.token_to_id("<|begin_of_text|>").is_some() { "<|begin_of_text|>" } else { "" };
            let sys_part = system_prompt.as_deref().map_or_else(String::new, |s| format!("<|header_start|>system<|header_end|>\n\n{s}<|eot|>"));
            format!("{bos}{sys_part}<|header_start|>user<|header_end|>\n\n{prompt}<|eot|><|header_start|>assistant<|header_end|>\n\n")
        } else if tok.token_to_id("<|start_header_id|>").is_some() {
            let sys_part = system_prompt.as_deref().map_or_else(String::new, |s| format!("<|start_header_id|>system<|end_header_id|>\n\n{s}<|eot_id|>"));
            format!("<|begin_of_text|>{sys_part}<|start_header_id|>user<|end_header_id|>\n\n{prompt}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n")
        } else if tok.token_to_id("<|message_user|>").is_some()
            && tok.token_to_id("<|message_model|>").is_some()
            && tok.token_to_id("<|content_text|>").is_some()
            && tok.token_to_id("<|end_message|>").is_some()
        {
            let sys_part = system_prompt.as_deref().map_or_else(String::new, |s| format!("<|message_system|><|content_text|>{s}<|end_message|>"));
            format!("{sys_part}<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|><|message_user|><|content_text|>{prompt}<|end_message|>")
        } else if tok.token_to_id("<|start|>").is_some()
            && tok.token_to_id("<|message|>").is_some()
            && tok.token_to_id("<|eot|>").is_some()
        {
            let bos = if tok.token_to_id("<|begin_of_text|>").is_some() { "<|begin_of_text|>" } else { "" };
            let sys_body = system_prompt.as_deref().unwrap_or("You are a helpful AI assistant.\nKnowledge cutoff: 2026-01-04.");
            format!(
                "{bos}<|start|>system<|message|>{sys_body}\n\nReasoning strength: high.\n\n# Valid recipients: \"self\", \"user\".<|eot|><|start|>user<|message|>{prompt}<|eot|><|start|>assistant"
            )
        } else if tok.token_to_id("<|turn>").is_some() && tok.token_to_id("<turn|>").is_some() {
            let bos = if tok.token_to_id("<bos>").is_some() { "<bos>" } else { "" };
            let no_think = if tok.token_to_id("<|channel>").is_some() && tok.token_to_id("<channel|>").is_some() {
                "<|channel>thought\n<channel|>"
            } else {
                ""
            };
            let sys_part = system_prompt.as_deref().map_or_else(String::new, |s| format!("<|turn>system\n{s}<turn|>\n"));
            format!("{bos}{sys_part}<|turn>user\n{prompt}<turn|>\n<|turn>model\n{no_think}")
        } else {
            eprintln!("unknown chat format: pass --raw or --chat-template <preset>");
            std::process::exit(2);
        };
        tok.encode(&rustmlx::vision::expand_media_marker(&tok, &text), add_special)?
    };
    let mut ids = ids;
    if let Some(st) = store.as_ref().filter(|_| !images.is_empty()) {
        let te = Instant::now();
        let mut img_ids = Vec::new();
        for f in &images {
            let bytes = std::fs::read(f).map_err(|e| rustmlx::Error::Io(format!("--image {f}: {e}")))?;
            let (mut p, t) = st.prepare(&bytes)?;
            st.ensure(&mut p)?;
            eprintln!("image {f}: {}x{} -> {} tokens", p.image.width, p.image.height, t.len());
            pending.push(p);
            img_ids.push(t);
        }
        let pad = st.placeholder();
        rustmlx::serve::media::splice(&mut ids, pad, &img_ids, &mut [])?;
        eprintln!("encoded {} image(s) in {:.2?}", images.len(), te.elapsed());
    }
    let mut stop: Vec<u32> = [
        "<|im_end|>",
        "<|endoftext|>",
        "<|eot_id|>",
        "<|eot|>",
        "<|end_of_text|>",
        "<｜end▁of▁sentence｜>",
        "<|content_model_end_sampling|>",
        "<|eom_id|>",
        "<|eom|>",
        "<turn|>",
        "<eos>",
        "<|tool_response>",
    ]
    .iter()
    .filter_map(|s| tok.token_to_id(s))
    .collect();
    if let Some(id) = tok.token_to_id("</s>").filter(|&id| tok.is_special_token(id))
        && !stop.contains(&id)
    {
        stop.push(id);
    }

    // KV cache mode and the memory it needs for the prompt plus max-tokens
    let mut cache = model.new_cache_with(kv)?;
    // the final length is known: reserve the stores once (no growth step, no copy of the whole cache at 2^k)
    let reserved = model.reserve_kv(&mut cache, ids.len() + max_new);
    let est = model.kv_estimate_reserved(ids.len(), ids.len() + max_new, reserved, &kv, rustmlx::kvcache::KvUse::PromptThenDecode);
    let limit = rustmlx::kvcache::check_memory(weight_bytes, &est)?;
    if kv != KvCacheConfig::default() || std::env::var("RX_STATS").is_ok() {
        eprintln!(
            "KV cache {kv:?}: {} bytes/token, {} rows/layer, {:.2} GB for {} tokens ({:.2} GB at peak) (weights {:.2} GB, limit {:.1} GB)",
            est.bytes_per_token,
            est.rows,
            est.bytes as f64 / 1e9,
            ids.len() + max_new,
            est.peak_bytes as f64 / 1e9,
            weight_bytes as f64 / 1e9,
            limit as f64 / 1e9
        );
    }

    let draft_model = if let Some(ref dpath) = draft_model_path {
        let ddir = std::path::Path::new(dpath.as_str());
        let mut dm = if ddir.extension().is_some_and(|e| e == "gguf") {
            let g = rustmlx::gguf::Gguf::open(ddir, device)?;
            g.check_arch()?;
            g.load_model_with(rustmlx::gguf::GgufLoadOptions { f32_residual, skip_mtp: true })?
        } else {
            LlamaModel::load(ddir, device)?
        };
        if dm.config.vocab_size != model.config.vocab_size {
            return Err(rustmlx::Error::InvalidArgument(format!(
                "--draft-model vocab_size ({}) != target vocab_size ({})",
                dm.config.vocab_size, model.config.vocab_size
            )));
        }
        dm.attn_impl = resolved_attn;
        dm.matmul_impl = matmul;
        dm.exec_mode = model.exec_mode;
        rustmlx::serve::check_draft_arch(&model, &dm, kv)?;
        Some(dm)
    } else {
        None
    };

    let t1 = Instant::now();
    let mut first: Option<std::time::Duration> = None;
    let mut printed = 0usize;
    let mut all = vec![];
    if params.temperature > 0.0 || !params.is_basic() {
        eprintln!("sampling: {params:?}, seed {seed}");
    }
    let breakers = if params.dry_multiplier > 0.0 && params.dry_penalty_last_n != 0 {
        dry_breakers_from_tokenizer(&tok, &params.dry_sequence_breakers)?
    } else {
        DryBreakers::default()
    };
    let mut sampler_state = SamplerState::new(&params, breakers, &ids);
    let mut on_tok = |t: u32| {
        first.get_or_insert(t1.elapsed());
        all.push(t);
        if let Ok(s) = tok.decode(&all, true) {
            let s = s.trim_end_matches('\u{fffd}');
            if s.len() > printed {
                print!("{}", &s[printed..]);
                let _ = std::io::stdout().flush();
                printed = s.len();
            }
        }
    };
    let (out, mtp_acc, mtp_prop, spec_label) = if let Some(ref dm) = draft_model {
        // Full sampler chain with exact verification: same tokens as the plain path below.
        let (toks, stats) = rustmlx::spec::generate_speculative_chain(
            &model,
            &mut cache,
            dm,
            kv,
            &ids,
            max_new,
            &stop,
            &params,
            &mut sampler_state,
            Key::new(seed),
            draft_k,
            &mut on_tok,
        )?;
        (toks, stats.total_accepted, stats.total_drafted, "Spec")
    } else {
        match (
            mtp_draft_k.filter(|&k| k > 0 && adapter.is_none()),
            model.mtp_head(),
        ) {
            (Some(k), Some(mtp)) => {
                let mut mtp_state = mtp.new_state(kv);
                let (toks, acc, prop) = mtp.generate_with_sampler_in(
                    &model,
                    &mut cache,
                    &mut mtp_state,
                    &ids,
                    max_new,
                    &stop,
                    &params,
                    &mut sampler_state,
                    Key::new(seed),
                    k,
                    &mut on_tok,
                )?;
                (toks, acc, prop, mtp.label())
            }
            _ => {
                let toks = model.generate_with_sampler_in(
                    &mut cache,
                    &ids,
                    max_new,
                    &stop,
                    &params,
                    &mut sampler_state,
                    Key::new(seed),
                    &mut on_tok,
                )?;
                (toks, 0, 0, "MTP")
            }
        }
    };
    println!();
    let total = t1.elapsed();
    if std::env::var("RX_STATS").is_ok() {
        eprintln!("fusion kernel cache: {:?}", rustmlx::fusion_cache_stats()?);
        let gib = |b: isize| b as f64 / (1u64 << 30) as f64;
        use rustmlx::alloc;
        eprintln!(
            "buffers: owned {:.2} GiB (peak {:.2}), mapped weight files {:.2} GiB, pooled idle {:.2} GiB",
            gib(alloc::owned_bytes()),
            gib(alloc::peak_owned_bytes()),
            gib(alloc::mapped_bytes()),
            gib(alloc::cached_bytes() as isize)
        );
        let (w_owned, w_mapped) = model.weight_bytes_split();
        eprintln!("weights: owned {:.2} GiB + mapped (viewed in place) {:.2} GiB", w_owned as f64 / (1u64 << 30) as f64, w_mapped as f64 / (1u64 << 30) as f64);
    }
    let prefill = first.unwrap_or(total);
    let decode_n = out.len().saturating_sub(1);
    if mtp_prop > 0 {
        eprintln!(
            "prompt {} tokens: {:.2?} ({:.1} tok/s) | generated {} tokens: {:.1} tok/s ({spec_label} accepted {mtp_acc}/{mtp_prop} = {:.1}%)",
            ids.len(),
            prefill,
            ids.len() as f64 / prefill.as_secs_f64(),
            out.len(),
            decode_n as f64 / (total - prefill).as_secs_f64().max(1e-9),
            100.0 * mtp_acc as f64 / mtp_prop as f64
        );
    } else {
        eprintln!(
            "prompt {} tokens: {:.2?} ({:.1} tok/s) | generated {} tokens: {:.1} tok/s",
            ids.len(),
            prefill,
            ids.len() as f64 / prefill.as_secs_f64(),
            out.len(),
            decode_n as f64 / (total - prefill).as_secs_f64().max(1e-9)
        );
    }
    Ok(())
}
