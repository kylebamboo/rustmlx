//! Perplexity and KL divergence of a GGUF model, computed exactly as the GGUF reference's
//! perplexity tool does (same chunks, scored positions, log-softmax precision, statistics and
//! base-file format; docs/EVAL.md), so the two engines can be compared number for number.
//!
//! cargo run --release -p rustmlx --example eval_ppl -- [flags]
//!
//!   -m FILE.gguf              the model (or `--logits FILE` to score saved logits instead)
//!   -f FILE                   corpus text (one trailing newline is dropped, as llama does)
//!   -c N                      context per chunk (default 512)
//!   --chunks N                at most N chunks (default: all; at least 1)
//!   --cpu                     run on the CPU (default GPU)
//!   --kl-divergence-base FILE without --kl-divergence: WRITE the reference perplexity tool's base file
//!                             (`_logits_`, u16 log-probs), readable by
//!                             the reference perplexity tool's `--kl-divergence`; with it: READ a base file
//!                             (llama's or ours) and take tokens, n_ctx and chunks from it
//!   --kl-divergence           score against the base: PPL, KLD, Δp, same top p
//!   --save-logits FILE        also write our format (`RXLOGIT1`, raw f32 logits of the scored
//!                             positions); usable as a base, or with --logits
//!   --logits FILE             take the model-side logits from a saved file (either format;
//!                             llama's u16 log-probs are decoded) instead of running a model
//!   --tokens-from FILE        PPL mode: take tokens, n_ctx and chunks from a saved file
//!                             (e.g. llama's base file) instead of tokenising -f
//!   --per-token FILE          KL mode: also write each scored token's KLD and Δp, one
//!                             `kld<TAB>dp` line per token in order (for paired comparisons)
//!   --kv-dtype f32|bf16|f16|default
//!                             run each chunk through a KV cache with this K/V store
//!                             (docs/FP_CONTRACT_KV_DTYPE.md) instead of the cacheless forward
//!                             (which attends over the unrounded f32 keys and values)
//!   --kv-quant none|q8|q4     KV cache quantisation (docs/FP_CONTRACT.md "KV cache modes")
//!   --kv-window N             KV sliding-window width (plus `--kv-sinks S` first positions)
//!   --kv-sinks S              sink positions kept with `--kv-window` (default 0)
//!   --prefill-chunk N         feed each chunk through the KV cache N tokens per step
//!   --attn exact|flash        cached attention implementation (docs/FP_CONTRACT_FLASH_KV.md)
//!
//! The tokens follow the reference perplexity tool: the whole corpus is tokenised with `parse_special` off
//! (the text of a control token such as `<|endoftext|>` is plain text; only user-defined tokens
//! are split out) and the vocabulary's BOS rule, but never an EOS (llama asserts `add_eos` is
//! off; pass it `--override-kv tokenizer.ggml.add_eos_token=bool:false` for files that set it).
//! With `add_bos` (the GGUF reference's rule, `Tokenizer::gguf_bos`), each chunk's first token is
//! replaced by BOS. The GGUF tokenizer is built only to tokenise `-f`: with `--kl-divergence` or
//! `--tokens-from` the tokens come from a file and only the BOS rule is read.

#![allow(dead_code)] // tests/eval_ppl.rs includes this file and uses part of it

#[path = "metrics.rs"]
pub mod metrics;

use metrics::{Chunks, ExactKld, Format, Header, Kld, Ppl, Rows};
use rustmlx::gguf::{Gguf, Value};
use rustmlx::nn::LlamaModel;
use rustmlx::tokenizer::Tokenizer;
use rustmlx::{Device, Error, Result};
use std::fs::File;
use std::io::{BufReader, BufWriter, Write};
use std::time::Instant;

const USAGE: &str = "usage: eval_ppl (-m MODEL.gguf | --logits FILE) [-f CORPUS] [-c 512] [--chunks N] [--cpu] \
[--kl-divergence-base FILE [--kl-divergence]] [--save-logits FILE] [--tokens-from FILE] [--per-token FILE] \
[--kv-dtype f32|bf16|f16|default] [--kv-quant none|q8|q4] [--kv-window N [--kv-sinks S]] [--prefill-chunk N] [--attn exact|flash] [--matmul exact|split-k] [--exact|--t2] [--f32-residual] [--prefetch] [--no-mmap]";

#[derive(Default, Debug)]
pub struct Args {
    pub model: Option<String>,
    pub corpus: Option<String>,
    pub n_ctx: Option<usize>,
    pub chunks: Option<usize>,
    pub cpu: bool,
    pub kl_base: Option<String>,
    pub kl: bool,
    pub save_logits: Option<String>,
    pub logits: Option<String>,
    pub tokens_from: Option<String>,
    pub per_token: Option<String>,
    pub kv_dtype: Option<String>,
    pub kv_quant: Option<String>,
    pub kv_window: Option<usize>,
    pub kv_sinks: Option<usize>,
    pub prefill_chunk: Option<usize>,
    pub attn: Option<String>,
    pub matmul: Option<String>,
    pub exact_t2: bool,
    pub f32_residual: bool,
    /// `--prefetch`: read the GGUF weights into the page cache in the background (set once by `run_cli`).
    pub prefetch: bool,
    /// `--no-mmap`: read weight files into memory instead of mapping them (set once by `run_cli`).
    pub no_mmap: bool,
}

impl Args {
    /// Plain PPL mode tokenising `-f` with the model's tokenizer: the only mode that builds it.
    pub fn tokenizes(&self) -> bool {
        !self.kl && self.tokens_from.is_none() && self.logits.is_none()
    }

    /// Cached-forward mode, if any cache or `--attn` flag was given (`None`: cacheless forward).
    pub fn kv_mode(&self) -> Result<Option<(rustmlx::AttnImpl, rustmlx::kvcache::KvCacheConfig)>> {
        if self.kv_dtype.is_none()
            && self.kv_quant.is_none()
            && self.kv_window.is_none()
            && self.kv_sinks.is_none()
            && self.prefill_chunk.is_none()
            && self.attn.is_none()
        {
            return Ok(None);
        }
        let attn = match self.attn.as_deref() {
            Some(s) => s.parse()?,
            None => rustmlx::AttnImpl::Exact,
        };
        let cfg = rustmlx::kvcache::KvCacheConfig {
            window: self.kv_window,
            sinks: self.kv_sinks.unwrap_or(0),
            quant: match self.kv_quant.as_deref() {
                Some(q) => rustmlx::kvcache::parse_kv_quant(q)?,
                None => None,
            },
            store_dtype: match self.kv_dtype.as_deref() {
                Some(s) => rustmlx::kvcache::parse_kv_dtype(s)?,
                None => None,
            },
            prefill_chunk: self.prefill_chunk,
        };
        Ok(Some((attn, cfg)))
    }
}

/// The command line (without the program name), checked for every mode.
pub fn parse_args(args: impl IntoIterator<Item = String>) -> std::result::Result<Args, String> {
    let mut a = Args::default();
    let mut it = args.into_iter();
    while let Some(f) = it.next() {
        let mut val = || it.next().ok_or_else(|| format!("{f} needs a value"));
        let num = |s: String| s.parse::<usize>().map_err(|_| format!("{f}: {s:?} is not a count"));
        match f.as_str() {
            "-m" | "--model" => a.model = Some(val()?),
            "-f" | "--file" => a.corpus = Some(val()?),
            "-c" | "--ctx-size" => a.n_ctx = Some(num(val()?)?),
            "--chunks" => a.chunks = Some(num(val()?)?),
            "--cpu" => a.cpu = true,
            "--exact" | "--t2" => a.exact_t2 = true,
            "--kl-divergence-base" => a.kl_base = Some(val()?),
            "--kl-divergence" => a.kl = true,
            "--save-logits" => a.save_logits = Some(val()?),
            "--logits" => a.logits = Some(val()?),
            "--tokens-from" => a.tokens_from = Some(val()?),
            "--per-token" => a.per_token = Some(val()?),
            "--kv-dtype" => a.kv_dtype = Some(val()?),
            "--kv-quant" => a.kv_quant = Some(val()?),
            "--kv-window" => a.kv_window = Some(num(val()?)?),
            "--kv-sinks" => a.kv_sinks = Some(num(val()?)?),
            "--prefill-chunk" => a.prefill_chunk = Some(num(val()?)?),
            "--attn" => a.attn = Some(val()?),
            "--matmul" => a.matmul = Some(val()?),
            "--f32-residual" => a.f32_residual = true,
            "--prefetch" => a.prefetch = true,
            "--no-mmap" => a.no_mmap = true,
            _ => return Err(format!("unknown flag {f}")),
        }
    }
    if a.model.is_some() == a.logits.is_some() {
        return Err("give exactly one of -m MODEL.gguf and --logits FILE".into());
    }
    if a.kl && a.kl_base.is_none() {
        return Err("--kl-divergence needs --kl-divergence-base FILE".into());
    }
    if a.chunks == Some(0) {
        return Err("--chunks must be at least 1".into());
    }
    if a.kv_window == Some(0) {
        return Err("--kv-window must be at least 1".into());
    }
    if a.prefill_chunk == Some(0) {
        return Err("--prefill-chunk must be at least 1".into());
    }
    if a.kv_sinks.is_some_and(|s| s > 0) && a.kv_window.is_none() {
        return Err("--kv-sinks needs --kv-window N".into());
    }
    if let Some(k) = &a.kv_dtype {
        rustmlx::kvcache::parse_kv_dtype(k).map_err(|e| format!("--kv-dtype: {e}"))?;
    }
    if let Some(q) = &a.kv_quant {
        rustmlx::kvcache::parse_kv_quant(q).map_err(|e| format!("--kv-quant: {e}"))?;
    }
    if let Some(s) = &a.attn {
        s.parse::<rustmlx::AttnImpl>().map_err(|e| format!("--attn: {e}"))?;
    }
    if let Some(s) = &a.matmul {
        s.parse::<rustmlx::MatmulImpl>().map_err(|e| format!("--matmul: {e}"))?;
    }
    if a.logits.is_some()
        && let Some(flag) = [
            a.kv_dtype.is_some().then_some("--kv-dtype"),
            a.kv_quant.is_some().then_some("--kv-quant"),
            a.kv_window.is_some().then_some("--kv-window"),
            a.kv_sinks.is_some().then_some("--kv-sinks"),
            a.prefill_chunk.is_some().then_some("--prefill-chunk"),
            a.attn.is_some().then_some("--attn"),
            a.matmul.is_some().then_some("--matmul"),
            a.f32_residual.then_some("--f32-residual"),
        ]
        .into_iter()
        .flatten()
        .next()
    {
        return Err(format!("{flag} needs a model (-m): --logits takes saved logits"));
    }
    if a.tokenizes() && a.corpus.is_none() {
        return Err("PPL mode needs -f CORPUS (or --tokens-from FILE)".into());
    }
    Ok(a)
}

fn ferr(path: &str) -> impl Fn(String) -> Error + '_ {
    move |e| Error::Format(format!("{path}: {e}"))
}

fn open(path: &str) -> Result<BufReader<File>> {
    File::open(path).map(|f| BufReader::with_capacity(1 << 22, f)).map_err(|e| Error::Io(format!("{path}: {e}")))
}

fn create(path: &str) -> Result<BufWriter<File>> {
    File::create(path).map(|f| BufWriter::with_capacity(1 << 22, f)).map_err(|e| Error::Io(format!("{path}: {e}")))
}

/// Where the model-side logits come from.
enum Source {
    Model { model: Box<LlamaModel>, n_vocab: usize, bos: Option<u32>, kv: Option<rustmlx::kvcache::KvCacheConfig> },
    File { header: Header, reader: BufReader<File> },
}

impl Source {
    /// Scored rows of chunk `i` as f32 logits [scored × n_vocab].
    fn rows(&mut self, ch: &Chunks, tokens: &[u32], i: usize) -> Result<Vec<f32>> {
        match self {
            Source::Model { model, n_vocab, bos, kv } => {
                let input = ch.input(tokens, i, *bos);
                let v = match kv {
                    // one cached forward of the whole chunk (its K/V through the store), all rows
                    Some(cfg) => {
                        let mut cache = model.new_cache_with(*cfg)?;
                        model.forward(&input, &mut cache, false)?.try_slice(0, ch.first(), ch.n_ctx - 1)?.to_vec()?
                    }
                    // one forward of the whole chunk; logits only for the scored positions
                    // (the output projection is per row, so these are the full forward's bits)
                    None => {
                        let h = model.hidden_states(&input)?;
                        let h = h.try_slice(0, ch.first(), ch.n_ctx - 1)?;
                        model.logits_from_hidden(&h)?.to_vec()?
                    }
                };
                let width = model.config.vocab_size;
                if width == *n_vocab {
                    return Ok(v);
                }
                // keep the tokenizer's vocabulary, as the GGUF reference's n_vocab is the token count
                Ok(v.chunks_exact(width).flat_map(|r| r[..*n_vocab].iter().copied()).collect())
            }
            Source::File { header, reader } => match header.read_rows(reader).map_err(Error::Format)? {
                Rows::Logits(v) => Ok(v),
                Rows::Coded(c) => {
                    let w = metrics::row_words(header.n_vocab);
                    Ok(c.chunks_exact(w).flat_map(|r| metrics::decode_row_as_logits(r, header.n_vocab)).collect())
                }
            },
        }
    }
}

#[allow(dead_code)]
fn main() -> Result<()> {
    run_cli(std::env::args().skip(1).collect())
}

pub fn run_cli(raw_args: Vec<String>) -> Result<()> {
    if raw_args.iter().any(|a| a == "-h" || a == "--help") {
        println!("rustmlx eval-ppl — chunked perplexity & KL-divergence evaluation (reference perplexity method)\n\n{USAGE}");
        return Ok(());
    }
    let a = match parse_args(raw_args) {
        Ok(a) => a,
        Err(m) => {
            eprintln!("eval_ppl: {m}\n{USAGE}");
            std::process::exit(2)
        }
    };
    rustmlx::set_prefetch_weight_files(a.prefetch);
    rustmlx::set_map_weight_files(!a.no_mmap);
    run(&a, &mut std::io::stdout().lock())
}

/// Run `a`: progress on stderr; the results (the PPL line and estimate, or the KL report) on
/// `out`.
pub fn run(a: &Args, out: &mut impl Write) -> Result<()> {
    let wio = |e: std::io::Error| Error::Io(format!("output: {e}"));
    let device = if a.cpu { Device::Cpu } else { Device::Gpu };
    let t0 = Instant::now();

    // the model side
    let mut tokenizer: Option<Tokenizer> = None;
    let mut source = if let Some(m) = &a.model {
        let g = Gguf::open(m, device)?;
        g.check_arch()?;
        let n_vocab = match g.get("tokenizer.ggml.tokens").and_then(Value::as_array) {
            Some(t) => t.len(),
            None => return Err(Error::Format(format!("{m}: no tokenizer.ggml.tokens"))),
        };
        // The GGUF reference's BOS rule: the tokenizer's own when it is built (only to tokenise -f),
        // else the same rule read on its own (the vocabulary may be one we cannot tokenise)
        let bos = if a.tokenizes() {
            let t = Tokenizer::from_gguf(&g)?;
            let b = t.adds_bos();
            tokenizer = Some(t);
            b
        } else {
            Tokenizer::gguf_bos(g.header())?
        };
        let mut model = g.load_model_with(rustmlx::gguf::GgufLoadOptions { f32_residual: a.f32_residual, ..Default::default() })?;
        if let Some(s) = &a.matmul {
            model.matmul_impl = s.parse()?;
        }
        model.exec_mode = if a.cpu || a.exact_t2 {
            rustmlx::ExecMode::Exact
        } else {
            rustmlx::ExecMode::Fast
        };
        // the KV cache mode against this model (refused before any output file is created)
        let kv = match a.kv_mode()? {
            Some((attn, cfg)) => {
                model.attn_impl = attn;
                if attn == rustmlx::AttnImpl::Flash {
                    if cfg.window.is_some() && cfg.quant.is_some() {
                        return Err(Error::Unsupported("flash attention does not combine a KV window with KV quantisation".into()));
                    }
                    if cfg.quant.is_some_and(|q| q.bits != 8) {
                        return Err(Error::Unsupported("flash attention needs an 8-bit KV cache; 4-bit is an experiment".into()));
                    }
                }
                model.new_cache_with(cfg)?;
                Some(cfg)
            }
            None => None,
        };
        if model.config.vocab_size < n_vocab {
            return Err(Error::Format(format!("{m}: output has {} rows for {n_vocab} tokens", model.config.vocab_size)));
        }
        eprintln!("loaded {m} in {:.2?} ({:?}, n_vocab {n_vocab}, add_bos {})", t0.elapsed(), device, bos.is_some());
        Source::Model { model: Box::new(model), n_vocab, bos, kv }
    } else {
        let p = a.logits.as_deref().unwrap_or_default();
        let mut reader = open(p)?;
        let header = Header::read(&mut reader).map_err(ferr(p))?;
        eprintln!("model-side logits from {p} ({:?}, n_ctx {}, {} chunks)", header.format, header.n_ctx, header.n_chunk);
        Source::File { header, reader }
    };
    // the base (KL mode), and the tokens
    let mut base: Option<(Header, BufReader<File>, String)> = None;
    let (tokens, ch) = if a.kl {
        let p = a.kl_base.clone().unwrap_or_default();
        let mut r = open(&p)?;
        let h = Header::read(&mut r).map_err(ferr(&p))?;
        if a.n_ctx.is_some_and(|c| c != h.n_ctx) {
            eprintln!("note: -c ignored, the base file was computed with n_ctx {}", h.n_ctx);
        }
        let ch = Chunks { n_ctx: h.n_ctx, n_chunk: a.chunks.map_or(h.n_chunk, |c| c.min(h.n_chunk)) };
        let tokens = h.tokens.clone();
        eprintln!("base {p}: {:?} format, n_ctx {}, n_vocab {}, {} chunks", h.format, h.n_ctx, h.n_vocab, h.n_chunk);
        base = Some((h, r, p));
        (tokens, ch)
    } else if let Some(p) = a.tokens_from.as_deref().or(a.logits.as_deref()) {
        let h = Header::read(&mut open(p)?).map_err(ferr(p))?;
        let ch = Chunks { n_ctx: h.n_ctx, n_chunk: a.chunks.map_or(h.n_chunk, |c| c.min(h.n_chunk)) };
        eprintln!("tokens from {p}: n_ctx {}, {} chunks", h.n_ctx, ch.n_chunk);
        (h.tokens, ch)
    } else {
        let (Some(f), Some(tok)) = (&a.corpus, &tokenizer) else {
            return Err(Error::InvalidArgument(format!("PPL mode needs -f CORPUS (or --tokens-from FILE)\n{USAGE}")));
        };
        let mut text = std::fs::read_to_string(f).map_err(|e| Error::Io(format!("{f}: {e}")))?;
        if text.ends_with('\n') {
            text.pop();
        }
        let t1 = Instant::now();
        // The reference perplexity tool: common_tokenize(ctx, text, add_special = true, parse_special = false)
        let mut ids = tok.encode_with(&text, false, false)?;
        if let Some(b) = tok.adds_bos() {
            ids.insert(0, b);
        }
        eprintln!("tokenized {} bytes into {} tokens in {:.2?}", text.len(), ids.len(), t1.elapsed());
        let ch = Chunks::new(ids.len(), a.n_ctx.unwrap_or(512), a.chunks).map_err(Error::InvalidArgument)?;
        (ids, ch)
    };

    let n_vocab = match &source {
        Source::Model { n_vocab, .. } => *n_vocab,
        Source::File { header, .. } => header.n_vocab,
    };
    if let Source::File { header, .. } = &source
        && (header.n_ctx != ch.n_ctx || header.n_chunk < ch.n_chunk || header.tokens[..ch.n_chunk * ch.n_ctx] != tokens[..ch.n_chunk * ch.n_ctx])
    {
        return Err(Error::InvalidArgument("--logits file was computed on other tokens or another n_ctx".into()));
    }
    if let Some((h, _, p)) = &base
        && h.n_vocab != n_vocab
    {
        return Err(Error::InvalidArgument(format!("{p}: vocabulary {} vs {n_vocab}", h.n_vocab)));
    }

    // outputs: llama base file (PPL mode) and our raw logits
    let header = |format| Header { format, n_ctx: ch.n_ctx, n_vocab, n_chunk: ch.n_chunk, tokens: tokens[..ch.n_chunk * ch.n_ctx].to_vec() };
    let mut llama_out = match (&a.kl_base, a.kl) {
        (Some(p), false) => {
            let mut w = create(p)?;
            header(Format::Coded).write(&mut w).map_err(ferr(p))?;
            Some((w, p.clone()))
        }
        _ => None,
    };
    let mut rx_out = match &a.save_logits {
        Some(p) => {
            let mut w = create(p)?;
            header(Format::Rx).write(&mut w).map_err(ferr(p))?;
            Some((w, p.clone()))
        }
        None => None,
    };

    eprintln!("{} chunks, n_ctx={}, {} scored tokens per chunk", ch.n_chunk, ch.n_ctx, ch.scored());
    let words = metrics::row_words(n_vocab);
    let mut ppl = Ppl::default();
    let mut kld = Kld::default();
    let mut exact: Option<ExactKld> = None;
    let mut coded = vec![0u16; ch.scored() * words];
    let t2 = Instant::now();
    let mut progress = String::new();
    for i in 0..ch.n_chunk {
        let rows = source.rows(&ch, &tokens, i)?;
        let targets = ch.targets(&tokens, i);
        if let Some((w, p)) = &mut rx_out {
            metrics::write_logits(w, &rows).map_err(ferr(p))?;
        }
        if let Some((h, r, p)) = &mut base {
            let b = h.read_rows(r).map_err(ferr(p))?;
            let b = match b {
                Rows::Coded(c) => c,
                Rows::Logits(l) => {
                    // our f32 base: the exact f64 KLD, and llama's coding for the llama figures
                    let e = exact.get_or_insert_with(ExactKld::default);
                    for (j, (q, bl)) in rows.chunks_exact(n_vocab).zip(l.chunks_exact(n_vocab)).enumerate() {
                        e.add(q, bl);
                        metrics::encode_row(bl, targets[j] as usize, &mut coded[j * words..(j + 1) * words]);
                    }
                    coded.clone()
                }
            };
            for (j, q) in rows.chunks_exact(n_vocab).enumerate() {
                kld.add(q, &b[j * words..(j + 1) * words], targets[j] as usize);
            }
            // from the running sums: sorting every value per chunk would be O(chunks²)
            let s = kld.progress();
            eprintln!(
                "{:4}    {:9.4} ± {:9.4}    {:10.5} ± {:10.5}    {:10.5} ± {:10.5}    {:6.3} ± {:6.3} %    {:6.3} ± {:6.3} %",
                i + 1,
                s.ppl.0,
                s.ppl.1,
                s.ln_ppl_ratio.0,
                s.ln_ppl_ratio.1,
                s.kld.0,
                s.kld.1,
                100.0 * s.rms_p_diff.0,
                100.0 * s.rms_p_diff.1,
                100.0 * s.same_top.0,
                100.0 * s.same_top.1
            );
        } else {
            for (j, q) in rows.chunks_exact(n_vocab).enumerate() {
                let tok = targets[j] as usize;
                // the base-writing mode computes its NLL in float, plain mode in double
                let v = if llama_out.is_some() {
                    metrics::encode_row(q, tok, &mut coded[j * words..(j + 1) * words])
                } else {
                    metrics::nll_plain(q, tok)
                };
                ppl.add(v);
            }
            if let Some((w, p)) = &mut llama_out {
                metrics::write_coded(w, &coded).map_err(ferr(p))?;
            }
            progress.push_str(&format!("[{}]{:.4},", i + 1, ppl.ppl()));
            eprint!("[{}]{:.4},", i + 1, ppl.ppl());
        }
        if i == 0 {
            eprintln!(" ({:.2?} per chunk)", t2.elapsed());
        }
    }
    eprintln!();
    for (w, p) in [llama_out.as_mut(), rx_out.as_mut()].into_iter().flatten() {
        w.flush().map_err(|e| Error::Io(format!("{p}: {e}")))?;
    }
    if let (true, Some(p)) = (a.kl, &a.per_token) {
        let mut t = String::new();
        for (k, d) in kld.kld_values.iter().zip(&kld.p_diff_values) {
            t.push_str(&format!("{k:e}\t{d:e}\n"));
        }
        std::fs::write(p, t).map_err(|e| Error::Io(format!("{p}: {e}")))?;
    }
    if a.kl {
        if kld.count < 100 {
            writeln!(out, "only {} scored tokens: no statistics (the reference perplexity tool needs 100)", kld.count).map_err(wio)?;
            return Ok(());
        }
        write!(out, "{}", kld.summary().report()).map_err(wio)?;
        if let Some(e) = &exact {
            let (k, u) = e.kld();
            writeln!(out, "\n====== Exact (unquantised f32 base, f64, full vocabulary) ======").map_err(wio)?;
            writeln!(out, "Mean    KLD: {k:10.6} ± {u:10.6} ({k:.3e} ± {u:.3e})").map_err(wio)?;
            if let Some((p99, max)) = e.p99_and_max() {
                writeln!(out, "99.0%   KLD: {p99:10.6} ({p99:.3e})").map_err(wio)?;
                writeln!(out, "Maximum KLD: {max:10.6} ({max:.3e})").map_err(wio)?;
            }
            writeln!(out, "Same top p: {:6.3} %", 100.0 * e.same_top()).map_err(wio)?;
        }
    } else {
        writeln!(out, "{progress}").map_err(wio)?;
        match ppl.estimate() {
            (p, Some(u)) => writeln!(out, "Final estimate: PPL = {p:.4} +/- {u:.5}"),
            (p, None) => writeln!(out, "Final estimate: PPL = {p:.4} (non-positive variance of log(prob))"),
        }
        .map_err(wio)?;
    }
    eprintln!("{} scored tokens in {:.2?}", if a.kl { kld.count } else { ppl.count }, t2.elapsed());
    Ok(())
}
