//! Perplexity and KL divergence of a GGUF model, computed exactly as llama.cpp's
//! `llama-perplexity` does (same chunks, scored positions, log-softmax precision, statistics and
//! base-file format; docs/EVAL.md), so the two engines can be compared number for number.
//!
//! cargo run --release -p rustmlx --example eval_ppl -- [flags]
//!
//!   -m FILE.gguf              the model (or `--logits FILE` to score saved logits instead)
//!   -f FILE                   corpus text (one trailing newline is dropped, as llama does)
//!   -c N                      context per chunk (default 512)
//!   --chunks N                at most N chunks (default: all)
//!   --cpu                     run on the CPU (default GPU)
//!   --kl-divergence-base FILE without --kl-divergence: WRITE llama-perplexity's base file
//!                             (`_logits_`, u16 log-probs), readable by
//!                             `llama-perplexity --kl-divergence`; with it: READ a base file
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
//!
//! The tokens follow llama-perplexity: the whole corpus is tokenised with the vocabulary's
//! BOS rule but never an EOS (llama asserts `add_eos` is off; pass it
//! `--override-kv tokenizer.ggml.add_eos_token=bool:false` for files that set it). With
//! `add_bos`, each chunk's first token is replaced by BOS.

#[path = "metrics.rs"]
mod metrics;

use metrics::{Chunks, ExactKld, Format, Header, Kld, Ppl, Rows};
use rustmlx::gguf::{Gguf, Value};
use rustmlx::nn::LlamaModel;
use rustmlx::tokenizer::Tokenizer;
use rustmlx::{Device, Error, Result};
use std::fs::File;
use std::io::{BufReader, BufWriter, Write};
use std::time::Instant;

const USAGE: &str = "usage: eval_ppl (-m MODEL.gguf | --logits FILE) [-f CORPUS] [-c 512] [--chunks N] [--cpu] \
[--kl-divergence-base FILE [--kl-divergence]] [--save-logits FILE] [--tokens-from FILE] [--per-token FILE]";

#[derive(Default)]
struct Args {
    model: Option<String>,
    corpus: Option<String>,
    n_ctx: Option<usize>,
    chunks: Option<usize>,
    cpu: bool,
    kl_base: Option<String>,
    kl: bool,
    save_logits: Option<String>,
    logits: Option<String>,
    tokens_from: Option<String>,
    per_token: Option<String>,
}

fn parse_args() -> Args {
    let usage = || -> ! {
        eprintln!("{USAGE}");
        std::process::exit(2)
    };
    let mut a = Args::default();
    let mut it = std::env::args().skip(1);
    while let Some(f) = it.next() {
        let mut val = || it.next().unwrap_or_else(|| usage());
        let num = |s: String| s.parse::<usize>().unwrap_or_else(|_| usage());
        match f.as_str() {
            "-m" | "--model" => a.model = Some(val()),
            "-f" | "--file" => a.corpus = Some(val()),
            "-c" | "--ctx-size" => a.n_ctx = Some(num(val())),
            "--chunks" => a.chunks = Some(num(val())),
            "--cpu" => a.cpu = true,
            "--kl-divergence-base" => a.kl_base = Some(val()),
            "--kl-divergence" => a.kl = true,
            "--save-logits" => a.save_logits = Some(val()),
            "--logits" => a.logits = Some(val()),
            "--tokens-from" => a.tokens_from = Some(val()),
            "--per-token" => a.per_token = Some(val()),
            _ => usage(),
        }
    }
    if a.model.is_some() == a.logits.is_some() || (a.kl && a.kl_base.is_none()) {
        usage();
    }
    a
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
    Model { model: Box<LlamaModel>, n_vocab: usize, bos: Option<u32> },
    File { header: Header, reader: BufReader<File> },
}

impl Source {
    /// Scored rows of chunk `i` as f32 logits [scored × n_vocab].
    fn rows(&mut self, ch: &Chunks, tokens: &[u32], i: usize) -> Result<Vec<f32>> {
        match self {
            Source::Model { model, n_vocab, bos } => {
                let input = ch.input(tokens, i, *bos);
                // one forward of the whole chunk; logits only for the scored positions
                // (the output projection is per row, so these are the full forward's bits)
                let h = model.hidden_states(&input)?;
                let h = h.try_slice(0, ch.first(), ch.n_ctx - 1)?;
                let v = model.logits_from_hidden(&h)?.to_vec()?;
                let width = model.config.vocab_size;
                if width == *n_vocab {
                    return Ok(v);
                }
                // keep the tokenizer's vocabulary, as llama.cpp's n_vocab is the token count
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

fn main() -> Result<()> {
    let a = parse_args();
    let device = if a.cpu { Device::Cpu } else { Device::Gpu };
    let t0 = Instant::now();

    // the model side
    let mut tokenizer: Option<(Tokenizer, Option<u32>)> = None;
    let mut source = if let Some(m) = &a.model {
        let g = Gguf::open(m, device)?;
        let n_vocab = match g.get("tokenizer.ggml.tokens").and_then(Value::as_array) {
            Some(t) => t.len(),
            None => return Err(Error::Format(format!("{m}: no tokenizer.ggml.tokens"))),
        };
        let add_bos = g.get("tokenizer.ggml.add_bos_token").and_then(Value::as_bool).unwrap_or(false);
        let bos = match g.get("tokenizer.ggml.bos_token_id").and_then(Value::as_u64) {
            Some(b) if add_bos => Some(u32::try_from(b).map_err(|_| Error::Format("bos id".into()))?),
            _ if add_bos => return Err(Error::Format(format!("{m}: add_bos_token without bos_token_id"))),
            _ => None,
        };
        tokenizer = Some((Tokenizer::from_gguf(&g)?, bos));
        let model = g.load_model()?;
        if model.config.vocab_size < n_vocab {
            return Err(Error::Format(format!("{m}: output has {} rows for {n_vocab} tokens", model.config.vocab_size)));
        }
        eprintln!("loaded {m} in {:.2?} ({:?}, n_vocab {n_vocab}, add_bos {add_bos})", t0.elapsed(), device);
        Source::Model { model: Box::new(model), n_vocab, bos }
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
        let (Some(f), Some((tok, bos))) = (&a.corpus, &tokenizer) else {
            eprintln!("PPL mode needs -f CORPUS (or --tokens-from FILE)\n{USAGE}");
            std::process::exit(2)
        };
        let mut text = std::fs::read_to_string(f).map_err(|e| Error::Io(format!("{f}: {e}")))?;
        if text.ends_with('\n') {
            text.pop();
        }
        let t1 = Instant::now();
        let mut ids = tok.encode(&text, false)?;
        if let Some(b) = bos {
            ids.insert(0, *b);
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
            header(Format::Llama).write(&mut w).map_err(ferr(p))?;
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
            let s = kld.summary();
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
            println!("only {} scored tokens: no statistics (llama-perplexity needs 100)", kld.count);
            return Ok(());
        }
        print!("{}", kld.summary().report());
        if let Some(e) = &exact {
            let (k, u) = e.kld();
            println!("\n====== Exact (unquantised f32 base, f64, full vocabulary) ======");
            println!("Mean    KLD: {k:10.6} ± {u:10.6}");
            println!("Same top p: {:6.3} %", 100.0 * e.same_top());
        }
    } else {
        println!("{progress}");
        match ppl.estimate() {
            (p, Some(u)) => println!("Final estimate: PPL = {p:.4} +/- {u:.5}"),
            (p, None) => println!("Final estimate: PPL = {p:.4} (non-positive variance of log(prob))"),
        }
    }
    eprintln!("{} scored tokens in {:.2?}", if a.kl { kld.count } else { ppl.count }, t2.elapsed());
    Ok(())
}
