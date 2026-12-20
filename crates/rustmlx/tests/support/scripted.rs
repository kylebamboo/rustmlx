//! A tiny model that generates a scripted token sequence, for serve tests that need exact
//! generated text (tool-call formats, message boundaries) through the real engine.
//!
//! The next token is a function of the current token plus a few "seen" flags: a flag is set when
//! a marker token appears anywhere in the context, prompt included. The flags come from one
//! attention head each, the lookup from the output head, and the layer has no other weights
//! (embedding = one-hot token + constant + flag columns), so greedy decoding at temperature 0
//! follows the rules exactly; a token no rule names gets logits of zero.
#![allow(dead_code)]

use crate::agentic::{gpt2_byte_char, http_raw};
use rustmlx::gguf::{ArrayValue, Header, Value};
use rustmlx::json::{self, Json};
use rustmlx::serve::{ServeConfig, ShutdownHandle, serve_with_listener};
use rustmlx::nn::{Config, LlamaModel, Weights};
use rustmlx::tokenizer::Tokenizer;
use rustmlx::{Array, Device, Dtype};
use std::collections::{BTreeSet, HashMap};
use std::net::{SocketAddr, TcpListener};
use std::sync::mpsc;

const HD: usize = 16;

/// A byte-level tokenizer: ids `0..256` are bytes, then each special token (control type), then
/// each ordinary multi-byte piece (never produced by encoding, only by the model).
pub struct Vocab {
    pub tok: Tokenizer,
    ids: HashMap<String, u32>,
    pub size: usize,
}

impl Vocab {
    pub fn new(specials: &[&str], pieces: &[&str], template: Option<&str>) -> Vocab {
        let mut tokens: Vec<String> = (0u8..=255).map(|b| gpt2_byte_char(b).to_string()).collect();
        let mut types = vec![1i32; 256];
        let mut ids = HashMap::new();
        for (list, ty) in [(specials, 3), (pieces, 1)] {
            for s in list {
                assert!(s.len() > 1 || ty == 3, "a one-byte piece would replace its byte token: {s}");
                ids.insert((*s).to_string(), tokens.len() as u32);
                tokens.push(s.bytes().map(gpt2_byte_char).collect());
                types.push(ty);
            }
        }
        let size = tokens.len();
        let mut metadata = vec![
            ("tokenizer.ggml.model".into(), Value::String("gpt2".into())),
            ("tokenizer.ggml.pre".into(), Value::String("qwen2".into())),
            ("tokenizer.ggml.tokens".into(), Value::Array(ArrayValue::String(tokens))),
            ("tokenizer.ggml.token_type".into(), Value::Array(ArrayValue::I32(types))),
            ("tokenizer.ggml.merges".into(), Value::Array(ArrayValue::String(vec![]))),
        ];
        if let Some(t) = template {
            metadata.push(("tokenizer.chat_template".into(), Value::String(t.into())));
        }
        let h = Header { version: 3, alignment: 32, metadata, tensors: vec![], data_start: 32 };
        Vocab { tok: Tokenizer::from_gguf_header(&h).unwrap(), ids, size }
    }

    /// The id of a special token or piece (or of a single ASCII byte).
    pub fn id(&self, text: &str) -> u32 {
        match self.ids.get(text) {
            Some(&i) => i,
            None if text.len() == 1 => u32::from(text.as_bytes()[0]),
            None => panic!("not in the vocabulary: {text}"),
        }
    }
}

/// `prev -> next` when every flag in `pos` is set and none in `neg` is; `top` is its logit.
pub struct Rule {
    prev: u32,
    next: u32,
    pos: Vec<usize>,
    neg: Vec<usize>,
    top: f32,
}

pub fn rule(prev: u32, next: u32, pos: &[usize], neg: &[usize]) -> Rule {
    Rule { prev, next, pos: pos.to_vec(), neg: neg.to_vec(), top: 40.0 }
}

impl Rule {
    /// Another logit than the default 40: a rule with a lower one is a runner-up (what a masked
    /// grammar falls back to) when it is above 24, what an unmet condition leaves a rule at.
    pub fn top(mut self, top: f32) -> Rule {
        self.top = top;
        self
    }
}

/// `flags[f]` lists the tokens that set flag `f`.
pub fn scripted_model(dev: Device, vocab: usize, flags: &[Vec<u32>], rules: &[Rule]) -> LlamaModel {
    let nf = flags.len();
    let d = vocab + 1 + 2 * nf;
    let (cst, feat, seen) = (vocab, vocab + 1, vocab + 1 + nf);
    let heads = nf.max(1);
    let cfg = format!(
        r#"{{"architectures":["Qwen3ForCausalLM"],"model_type":"qwen3","hidden_size":{d},"num_hidden_layers":1,
        "num_attention_heads":{heads},"num_key_value_heads":{heads},"head_dim":{HD},"intermediate_size":16,
        "vocab_size":{vocab},"rms_norm_eps":1e-6,"tie_word_embeddings":false,"rope_theta":10000.0}}"#
    );
    let cfg = Config::from_json(&json::parse(&cfg).unwrap()).unwrap();
    let mut a: HashMap<String, Array> = HashMap::new();
    let mut put = |name: &str, shape: &[usize], f: &dyn Fn(&mut [f32])| {
        let mut v = vec![0.0f32; shape.iter().product()];
        f(&mut v);
        a.insert(name.into(), Array::from_slice(&v, shape, dev).unwrap().try_astype(Dtype::BF16).unwrap());
    };
    put("model.embed_tokens.weight", &[vocab, d], &|v| {
        for t in 0..vocab {
            v[t * d + t] = 1.0;
            v[t * d + cst] = 1.0;
        }
        for (f, toks) in flags.iter().enumerate() {
            for &t in toks {
                v[t as usize * d + feat + f] = 1.0;
            }
        }
    });
    let l = "model.layers.0";
    let ones = |v: &mut [f32]| v.fill(1.0);
    put(&format!("{l}.input_layernorm.weight"), &[d], &ones);
    put(&format!("{l}.post_attention_layernorm.weight"), &[d], &ones);
    // Head f: the query is constant, the key is set only by a flag token, the value carries the flag.
    // Everything sits in the last head dimension (the slowest rotary pair), so positions barely turn it.
    put(&format!("{l}.self_attn.q_proj.weight"), &[heads * HD, d], &|v| (0..nf).for_each(|f| v[(f * HD + HD - 1) * d + cst] = 1.0));
    put(&format!("{l}.self_attn.k_proj.weight"), &[heads * HD, d], &|v| (0..nf).for_each(|f| v[(f * HD + HD - 1) * d + feat + f] = 1.0));
    // A flag token has three ones, so the layer norm scales it by sqrt(d / 3).
    let unscale = (3.0 / d as f32).sqrt();
    put(&format!("{l}.self_attn.v_proj.weight"), &[heads * HD, d], &|v| (0..nf).for_each(|f| v[f * HD * d + feat + f] = unscale));
    put(&format!("{l}.self_attn.o_proj.weight"), &[d, heads * HD], &|v| (0..nf).for_each(|f| v[(seen + f) * heads * HD + f * HD] = 1.0));
    put(&format!("{l}.self_attn.q_norm.weight"), &[HD], &|v| v[HD - 1] = 2.0);
    put(&format!("{l}.self_attn.k_norm.weight"), &[HD], &|v| v[HD - 1] = 2.0);
    put(&format!("{l}.mlp.gate_proj.weight"), &[16, d], &|_| {});
    put(&format!("{l}.mlp.up_proj.weight"), &[16, d], &|_| {});
    put(&format!("{l}.mlp.down_proj.weight"), &[d, 16], &|_| {});
    put("model.norm.weight", &[d], &ones);
    put("lm_head.weight", &[vocab, d], &|v| {
        for r in rules {
            let row = r.next as usize * d;
            // Satisfied: `top`. Each missing positive flag or present negative flag costs 16, and
            // a set positive flag adds 16 to the rule's token after any other token too (a leak
            // that stays below every `top` in use). One rule per (prev, next) pair: they add up.
            v[row + r.prev as usize] += r.top - 16.0 * r.pos.len() as f32;
            for &f in &r.pos {
                v[row + seen + f] += 16.0;
            }
            for &f in &r.neg {
                v[row + seen + f] -= 16.0;
            }
        }
    });
    LlamaModel::from_weights(cfg, &Weights::from_arrays(a), dev).unwrap()
}

// Serving a scripted model and asking it for chat completions.

/// What a request produced.
#[derive(Debug, PartialEq)]
pub struct Reply {
    pub finish: String,
    pub content: String,
    pub reasoning: String,
    pub calls: Vec<(String, String)>,
    pub completion_tokens: u64,
}

pub const TOOLS: &str = r#"[{"type":"function","function":{"name":"shell","description":"Run","parameters":{"type":"object","properties":{"command":{"type":"string"}},"required":["command"]}}},
 {"type":"function","function":{"name":"read_file","description":"Read","parameters":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}}}]"#;

pub fn body(selector: &str, choice: &str, stream: bool, stop: &str) -> String {
    // `choice` "-" sends no tools at all.
    let choice = if choice.starts_with('{') { choice.to_string() } else { format!("\"{choice}\"") };
    // `stop` may carry its own `max_tokens`.
    let max = if stop.contains("max_tokens") { "" } else { r#""max_tokens":64,"# };
    let tools = if choice == "\"-\"" { String::new() } else { format!(r#""tools":{TOOLS},"tool_choice":{choice},"#) };
    format!(
        r#"{{"messages":[{{"role":"user","content":"{selector}"}}],{max}"temperature":0.0,{tools}
        "stream":{stream},"stream_options":{{"include_usage":true}}{stop}}}"#
    )
}

pub fn ask(addr: SocketAddr, selector: &str, choice: &str, stream: bool, stop: &str) -> Reply {
    let (st, raw) = http_raw(addr, "/v1/chat/completions", &body(selector, choice, stream, stop));
    assert_eq!(st, 200, "{raw}");
    let mut r = Reply { finish: String::new(), content: String::new(), reasoning: String::new(), calls: Vec::new(), completion_tokens: 0 };
    if !stream {
        let j = json::parse(&raw).unwrap();
        let ch = &j.get("choices").unwrap().as_array().unwrap()[0];
        r.finish = ch.get("finish_reason").and_then(Json::as_str).unwrap().into();
        let m = ch.get("message").unwrap();
        r.content = m.get("content").and_then(Json::as_str).unwrap_or("").into();
        r.reasoning = m.get("reasoning_content").and_then(Json::as_str).unwrap_or("").into();
        for c in m.get("tool_calls").and_then(Json::as_array).unwrap_or(&[]) {
            let f = c.get("function").unwrap();
            r.calls.push((f.get("name").and_then(Json::as_str).unwrap().into(), f.get("arguments").and_then(Json::as_str).unwrap().into()));
        }
        r.completion_tokens = j.get("usage").and_then(|u| u.get("completion_tokens")).and_then(Json::as_u64).unwrap();
        return r;
    }
    for line in raw.lines().filter_map(|l| l.strip_prefix("data: ")).filter(|l| *l != "[DONE]") {
        let j = json::parse(line).unwrap();
        if let Some(u) = j.get("usage").filter(|u| !matches!(u, Json::Null)) {
            r.completion_tokens = u.get("completion_tokens").and_then(Json::as_u64).unwrap();
        }
        let Some(ch) = j.get("choices").and_then(Json::as_array).and_then(|c| c.first()) else { continue };
        if let Some(f) = ch.get("finish_reason").and_then(Json::as_str) {
            r.finish = f.into();
        }
        let Some(d) = ch.get("delta") else { continue };
        r.content.push_str(d.get("content").and_then(Json::as_str).unwrap_or(""));
        r.reasoning.push_str(d.get("reasoning_content").and_then(Json::as_str).unwrap_or(""));
        for c in d.get("tool_calls").and_then(Json::as_array).unwrap_or(&[]) {
            let i = c.get("index").and_then(Json::as_u64).unwrap() as usize;
            let f = c.get("function").unwrap();
            if r.calls.len() <= i {
                r.calls.resize(i + 1, (String::new(), String::new()));
            }
            r.calls[i].0.push_str(f.get("name").and_then(Json::as_str).unwrap_or(""));
            r.calls[i].1.push_str(f.get("arguments").and_then(Json::as_str).unwrap_or(""));
        }
    }
    r
}

/// Serve `model` over `tok` until the returned handle is shut down.
pub fn serve(vocab: Vocab, model: impl FnOnce(&Vocab) -> rustmlx::nn::LlamaModel + Send + 'static) -> (ShutdownHandle, std::thread::JoinHandle<()>) {
    serve_slots(vocab, 1, model)
}

pub fn serve_slots(vocab: Vocab, slots: usize, model: impl FnOnce(&Vocab) -> rustmlx::nn::LlamaModel + Send + 'static) -> (ShutdownHandle, std::thread::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let (tx, rx) = mpsc::channel::<ShutdownHandle>();
    let th = std::thread::spawn(move || {
        let model = model(&vocab);
        let cfg = ServeConfig { slots, ctx_size: 1024, default_max_tokens: 64, api_key: Some("test-key".into()), ..ServeConfig::default() };
        let (_h, res) = serve_with_listener(listener, &model, &vocab.tok, cfg, Some(tx)).unwrap();
        res.unwrap();
    });
    (rx.recv().unwrap(), th)
}

/// Run every scenario both ways and check the pair agrees; returns the non-streamed reply.
pub fn both(addr: SocketAddr, selector: &str, choice: &str, stop: &str) -> Reply {
    let plain = ask(addr, selector, choice, false, stop);
    let streamed = ask(addr, selector, choice, true, stop);
    assert_eq!(plain, streamed, "streamed and not streamed disagree for {selector}/{choice}");
    plain
}

pub const SHELL_LS: (&str, &str) = ("shell", r#"{"command":"ls"}"#);
pub const READ_A: (&str, &str) = ("read_file", r#"{"path":"a.txt"}"#);

pub fn calls(v: &[(&str, &str)]) -> Vec<(String, String)> {
    v.iter().map(|(a, b)| ((*a).to_string(), (*b).to_string())).collect()
}

impl Reply {
    pub fn thinking(mut self, reasoning: &str) -> Reply {
        self.reasoning = reasoning.into();
        self
    }
}

pub fn reply(finish: &str, content: &str, c: &[(&str, &str)], tokens: u64) -> Reply {
    Reply { finish: finish.into(), content: content.into(), reasoning: String::new(), calls: calls(c), completion_tokens: tokens }
}


/// Flags and rules that make the model produce each scenario's tokens after its selector token
/// (the last prompt token): `(selector, tokens)`. A token that must continue differently in
/// different places is told apart by the tokens seen before it; the tokens in `exclude` are in
/// every prompt and never serve as flags.
fn all_at(all: &BTreeSet<u32>, f: usize) -> u32 {
    *all.iter().nth(f).unwrap()
}

pub fn compile_script(v: &Vocab, exclude: &[&str], scenarios: &[(&str, Vec<&str>)]) -> (Vec<Vec<u32>>, Vec<Rule>) {
    let gone: BTreeSet<u32> = exclude.iter().map(|t| v.id(t)).collect();
    // (previous token, tokens seen so far, next token)
    let mut ctx: Vec<(u32, BTreeSet<u32>, u32)> = Vec::new();
    for (sel, seq) in scenarios {
        let mut seen = BTreeSet::from([v.id(sel)]);
        let mut prev = v.id(sel);
        for t in seq {
            let next = v.id(t);
            ctx.push((prev, seen.clone(), next));
            seen.insert(next);
            prev = next;
        }
    }
    let all: BTreeSet<u32> = ctx.iter().flat_map(|(_, s, n)| s.iter().copied().chain([*n])).filter(|t| !gone.contains(t)).collect();
    let flags: Vec<Vec<u32>> = all.iter().map(|&t| vec![t]).collect();
    let at = |t: u32| all.iter().position(|&x| x == t).unwrap();
    let mut rules = Vec::new();
    let prevs: BTreeSet<u32> = ctx.iter().map(|c| c.0).collect();
    for &prev in &prevs {
        let here: Vec<&(u32, BTreeSet<u32>, u32)> = ctx.iter().filter(|c| c.0 == prev).collect();
        let nexts: BTreeSet<u32> = here.iter().map(|c| c.2).collect();
        for &n in &nexts {
            let mine: Vec<&BTreeSet<u32>> = here.iter().filter(|c| c.2 == n).map(|c| &c.1).collect();
            let others: Vec<&BTreeSet<u32>> = here.iter().filter(|c| c.2 != n).map(|c| &c.1).collect();
            let mut left = mine.clone();
            let mut first = true;
            // One rule per group of contexts that share the flags telling them from the others; the
            // later ones are bonuses (they add 16 when met, 0 when one flag is off).
            while let Some(&m0) = left.first() {
                let mut open = others.clone();
                let (mut pos, mut neg) = (Vec::new(), Vec::new());
                while !open.is_empty() {
                    let covers = |t: u32, p: bool| open.iter().filter(|o| o.contains(&t) != p).count();
                    let shared = |t: u32, p: bool| left.iter().filter(|c| c.contains(&t) == p).count();
                    let (t, p) = all
                        .iter()
                        .flat_map(|&t| [(t, true), (t, false)])
                        .filter(|&(t, p)| m0.contains(&t) == p && covers(t, p) > 0)
                        .max_by_key(|&(t, p)| (covers(t, p), shared(t, p)))
                        .unwrap_or_else(|| panic!("script is ambiguous after token {prev}"));
                    open.retain(|o| o.contains(&t) == p);
                    if p { pos.push(at(t)) } else { neg.push(at(t)) }
                }
                let met = |c: &BTreeSet<u32>| pos.iter().all(|&f| c.contains(&all_at(&all, f))) && neg.iter().all(|&f| !c.contains(&all_at(&all, f)));
                left.retain(|c| !met(c));
                let r = rule(prev, n, &pos, &neg);
                rules.push(if first { r } else { r.top(16.0) });
                first = false;
            }
        }
    }
    (flags, rules)
}
