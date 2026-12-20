//! Bounded-string (`minLength`/`maxLength`) grammar masks: the trie walk's run-length bulk accept
//! (byte and UTF-8 character runs) must match a brute-force per-token `step_token` oracle bit for
//! bit at every byte offset, including right at the length bounds, and stay exact when several
//! threads share one compiled grammar's lazily built DFA.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use rustmlx::gguf::{ArrayValue, Header, Value};
use rustmlx::grammar::{ForcedProbe, Grammar, GrammarPdaState, VocabByteTrie, compile_gbnf, compile_json_schema};
use rustmlx::json;
use rustmlx::tokenizer::Tokenizer;

fn gpt2_byte_char(b: u8) -> char {
    let direct = |x: u8| (33..=126).contains(&x) || (161..=172).contains(&x) || x >= 174;
    if direct(b) {
        b as char
    } else {
        char::from_u32(256 + (0..b).filter(|&p| !direct(p)).count() as u32).unwrap()
    }
}

/// Byte-level vocab: all 256 single bytes plus multi-char ASCII words, whole and split multi-byte
/// UTF-8 characters, quotes, escapes and a long token, then `<|im_end|>`.
fn trie() -> (VocabByteTrie, usize) {
    let mut tokens: Vec<String> = (0u8..=255).map(|b| gpt2_byte_char(b).to_string()).collect();
    let mut words: Vec<Vec<u8>> = [
        "ab", "abc", "abcd", "abcdefgh", " the", " revenue rose", "é", "漢字", "🚀", "a漢", "漢a", "\"",
        "\",", "a\"", "\\n", "\\\"", "\\u00e9", "\\", "x\\", "\n", "a\nb", "ab\"}", "       ", "dd", "ddd", "dddd",
    ]
    .iter()
    .map(|w| w.as_bytes().to_vec())
    .collect();
    words.push("abcdefghij".repeat(30).into_bytes()); // longer than RUN_CAP
    words.push(vec![0xe6, 0xbc]); // first two bytes of '漢'
    words.push(vec![0xa2]); // a lone continuation byte
    words.push(vec![b'a', 0xe6]); // ASCII then a lead byte
    for w in words {
        tokens.push(w.into_iter().map(gpt2_byte_char).collect());
    }
    tokens.push("<|im_end|>".into());
    let eos = (tokens.len() - 1) as u32;
    let mut types = vec![1i32; tokens.len() - 1];
    types.push(3);
    let nv = tokens.len();
    let h = Header {
        version: 3,
        alignment: 32,
        metadata: vec![
            ("tokenizer.ggml.model".into(), Value::String("gpt2".into())),
            ("tokenizer.ggml.pre".into(), Value::String("qwen2".into())),
            ("tokenizer.ggml.tokens".into(), Value::Array(ArrayValue::String(tokens))),
            ("tokenizer.ggml.token_type".into(), Value::Array(ArrayValue::I32(types))),
            ("tokenizer.ggml.merges".into(), Value::Array(ArrayValue::String(vec![]))),
            ("tokenizer.ggml.eos_token_id".into(), Value::U32(eos)),
        ],
        tensors: vec![],
        data_start: 32,
    };
    let tok = Tokenizer::from_gguf_header(&h).unwrap();
    (VocabByteTrie::build(&tok, &[eos], nv).unwrap(), nv)
}

fn grammar() -> Grammar {
    let schema = json::parse(
        r#"{"type":"object","properties":{
            "s":{"type":"string","minLength":3,"maxLength":7},
            "t":{"type":"string","maxLength":300},
            "u":{"type":"string","minLength":2}
        },"required":["s","t","u"]}"#,
    )
    .unwrap();
    compile_json_schema(&schema).unwrap()
}

/// Walk `trace` byte by byte, checking mask, count, singleton and probe against the oracle.
fn check_trace(g: &Grammar, trie: &VocabByteTrie, nv: usize, trace: &[u8]) {
    let mut st: GrammarPdaState = g.start_state().unwrap();
    let mut mask = vec![0u32; nv];
    let (mut sparse, mut dense) = (Vec::new(), Vec::new());
    for i in 0..=trace.len() {
        let (cnt, single) = st.fill_allowed_mask(trie, &mut mask).unwrap();
        let mut oracle = vec![0u32; nv];
        for id in 0..nv as u32 {
            if st.step_token(trie, id).unwrap().is_some() {
                oracle[id as usize] = 1;
            }
        }
        let n = oracle.iter().filter(|&&x| x != 0).count();
        assert_eq!(mask, oracle, "mask mismatch at byte offset {i} of {:?}", String::from_utf8_lossy(trace));
        assert_eq!(cnt, n, "count mismatch at offset {i}");
        let want_single = (n == 1).then(|| oracle.iter().position(|&x| x != 0).unwrap() as u32);
        assert_eq!(single, want_single, "singleton mismatch at offset {i}");
        let want_probe = match want_single {
            Some(t) => ForcedProbe::Forced(t),
            None if n == 0 => ForcedProbe::DeadEnd,
            None => ForcedProbe::Multiple,
        };
        assert_eq!(st.probe_forced_token(trie, nv).unwrap(), want_probe, "probe mismatch at offset {i}");
        // The sparse/dense collector agrees with the dense mask.
        let o = st.fill_allowed_sparse_or_mask(trie, nv, &mut sparse, &mut dense).unwrap();
        let got: Vec<u32> = match o {
            rustmlx::grammar::AllowedOutcome::Dense => (0..nv as u32).filter(|&t| dense[t as usize] != 0).collect(),
            rustmlx::grammar::AllowedOutcome::Sparse => sparse.clone(),
            rustmlx::grammar::AllowedOutcome::Forced(t) => vec![t],
            rustmlx::grammar::AllowedOutcome::DeadEnd => vec![],
        };
        let want: Vec<u32> = (0..nv as u32).filter(|&t| oracle[t as usize] != 0).collect();
        assert_eq!(got, want, "sparse/dense collector mismatch at offset {i}");
        if i < trace.len() {
            st = st.step_bytes(&trace[i..=i]).unwrap().expect("trace byte rejected");
        }
    }
    assert!(st.is_accepting());
}

fn traces() -> Vec<String> {
    let t300: String = "Revenue rose 12% — café 漢字 🚀 \\\"q\\\" ok. ".chars().cycle().take(300).collect();
    vec![
        // `s` at minLength, `t` empty, `u` at minLength.
        r#"{"s":"abc","t":"","u":"xy"}"#.into(),
        // `s` at maxLength with multi-byte characters counted as one each; `t` at maxLength.
        format!(r#"{{"s":"漢é🚀abcd","t":"{t300}","u":"long unbounded tail 漢字 \\n done"}}"#),
        // Escapes right at the bound.
        r#"{"s":"ab\n\u00e9\"\\x","t":"a\"b","u":"\\\\"}"#.into(),
    ]
}

#[test]
fn bounded_string_run_bulk_matches_bruteforce_oracle() {
    let (trie, nv) = trie();
    for t in traces() {
        check_trace(&grammar(), &trie, nv, t.as_bytes());
    }
}

/// ASCII-only counted repetition: byte runs (no UTF-8 character runs) do the bulk accepting.
#[test]
fn bounded_ascii_repetition_byte_run_matches_bruteforce_oracle() {
    let (trie, nv) = trie();
    let g = compile_gbnf(r#"root ::= "\"" [a-z ]{2,9} "\"" [a-j]{0,60} "!""#).unwrap();
    let long: String = "abcdefghij".repeat(6);
    for t in ["\"ab\"!", "\"abcdefghi\"!", "\"the abc\"abcd!"] {
        check_trace(&g, &trie, nv, t.as_bytes());
    }
    check_trace(&g, &trie, nv, format!("\"ab cd\"{long}!").as_bytes());
}

/// Run-chain lookahead must not fail a mask: this grammar's branching exceeds the PDA state cap
/// only far deeper than any vocab token reaches, so every step stays maskable.
#[test]
fn run_lookahead_past_token_depth_does_not_fail_mask() {
    let (trie, nv) = trie();
    let g = compile_gbnf("root ::= x\nx ::= [d-h] x \"b\" | [d-h] x \"c\" | \"\"").unwrap();
    for t in ["", "db", "ddbc", "dddbcb"] {
        check_trace(&g, &trie, nv, t.as_bytes());
    }
}

#[test]
fn bounded_string_masks_exact_with_threads_sharing_one_grammar() {
    let (trie, nv) = trie();
    let g = grammar(); // one lazily built DFA, raced by all threads from cold
    let traces = traces();
    std::thread::scope(|s| {
        for k in 0..8 {
            let (g, trie, t) = (&g, &trie, &traces[k % traces.len()]);
            s.spawn(move || check_trace(g, trie, nv, t.as_bytes()));
        }
    });
}
