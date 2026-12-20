//! Grammar-constrained decoding CPU throughput: per-token allowed-set walk + advance, on N threads
//! sharing one compiled grammar (as `serve` slots do).
//!
//! ```text
//! cargo run --release --example bench_grammar -- <model.gguf> <schema.json> <instance.json> [threads] [reps]
//! ```
//!
//! Each thread tokenizes `instance.json`, then for every token runs the masking walk
//! (`fill_allowed_sparse_or_mask`) and the advance (`step_token`), like one decode step of a slot.

use rustmlx::Device;
use rustmlx::grammar::{VocabByteTrie, compile_json_schema};
use rustmlx::tokenizer::Tokenizer;
use std::time::Instant;

fn main() -> rustmlx::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 3 {
        eprintln!("usage: bench_grammar <model.gguf> <schema.json> <instance.json> [threads] [reps]");
        std::process::exit(2);
    }
    let threads: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(8).max(1);
    let reps: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(3).max(1);
    let g = rustmlx::gguf::Gguf::open(&args[0], Device::Cpu)?;
    let tok = Tokenizer::from_gguf(&g)?;
    let read = |p: &str| std::fs::read_to_string(p).map_err(|e| rustmlx::Error::InvalidArgument(format!("{p}: {e}")));
    let schema = rustmlx::json::parse(&read(&args[1])?)
        .map_err(|e| rustmlx::Error::InvalidArgument(format!("schema: {e:?}")))?;
    let instance = read(&args[2])?;
    let ids = tok.encode(instance.trim(), false)?;
    let stop: Vec<u32> = ["<|im_end|>", "<|endoftext|>"].iter().filter_map(|t| tok.token_to_id(t)).collect();
    let vocab = tok.vocab_size();
    let trie = VocabByteTrie::build(&tok, &stop, vocab)?;
    let grammar = compile_json_schema(&schema)?;
    println!("tokens/trace={} vocab={vocab} threads={threads} reps={reps}", ids.len());

    // `BENCH_GRAMMAR_DUMP=path`: write one `count hash` line per step (sorted allowed ids), to diff
    // allowed sets across implementations.
    if let Some(path) = std::env::var_os("BENCH_GRAMMAR_DUMP") {
        let mut st = grammar.start_state()?;
        let (mut sparse, mut dense) = (Vec::new(), Vec::new());
        let mut out = String::new();
        for &id in &ids {
            let o = st.fill_allowed_sparse_or_mask(&trie, vocab, &mut sparse, &mut dense)?;
            let allowed: Vec<u32> = match o {
                rustmlx::grammar::AllowedOutcome::Dense => {
                    (0..vocab as u32).filter(|&t| dense[t as usize] != 0).collect()
                }
                rustmlx::grammar::AllowedOutcome::Forced(t) => vec![t],
                rustmlx::grammar::AllowedOutcome::DeadEnd => vec![],
                rustmlx::grammar::AllowedOutcome::Sparse => sparse.clone(),
            };
            let h = allowed.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &t| (h ^ u64::from(t)).wrapping_mul(0x100_0000_01b3));
            let probe = st.probe_forced_token(&trie, vocab)?;
            out.push_str(&format!("{} {h:016x} {probe:?}\n", allowed.len()));
            st = st.step_token(&trie, id)?.ok_or_else(|| rustmlx::Error::Internal(format!("rejected {id}")))?;
        }
        std::fs::write(&path, out).map_err(|e| rustmlx::Error::Internal(e.to_string()))?;
        println!("dumped {} steps", ids.len());
        return Ok(());
    }

    // Cold pass (single thread) fills the lazily built DFA, as the first requests of a server do.
    let t = Instant::now();
    walk(&grammar, &trie, &ids, vocab)?;
    println!("cold single-thread pass: {:.1} ms", t.elapsed().as_secs_f64() * 1e3);

    for n in [1, threads] {
        let t = Instant::now();
        std::thread::scope(|s| -> rustmlx::Result<()> {
            let hs: Vec<_> = (0..n)
                .map(|_| {
                    s.spawn(|| -> rustmlx::Result<()> {
                        for _ in 0..reps {
                            walk(&grammar, &trie, &ids, vocab)?;
                        }
                        Ok(())
                    })
                })
                .collect();
            for h in hs {
                h.join().map_err(|_| rustmlx::Error::Internal("bench worker panicked".into()))??;
            }
            Ok(())
        })?;
        let secs = t.elapsed().as_secs_f64();
        let steps = (n * reps * ids.len()) as f64;
        println!(
            "threads={n}: {:.1} ms wall, {:.1} us/token-step per thread, {:.0} token-steps/s aggregate",
            secs * 1e3,
            secs * 1e6 * n as f64 / steps,
            steps / secs
        );
    }
    Ok(())
}

fn walk(grammar: &rustmlx::grammar::Grammar, trie: &VocabByteTrie, ids: &[u32], vocab: usize) -> rustmlx::Result<()> {
    let mut st = grammar.start_state()?;
    let (mut sparse, mut dense) = (Vec::new(), Vec::new());
    for &id in ids {
        st.fill_allowed_sparse_or_mask(trie, vocab, &mut sparse, &mut dense)?;
        st = st
            .step_token(trie, id)?
            .ok_or_else(|| rustmlx::Error::Internal(format!("grammar rejected token {id}")))?;
    }
    Ok(())
}
