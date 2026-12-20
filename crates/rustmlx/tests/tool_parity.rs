//! Differential tool-calling parity with the reference server (`fixtures/tool_parity.json`,
//! `docs/SERVE_TOOLS.md` § Parity fixtures). Each case is a token sequence generated on a real
//! model vocabulary, with what the reference recorded for it: after which token its grammar first
//! constrained the output, which token its grammar rejected, and the final parsed message. The
//! sequence is replayed through the stream decoder, the call-open detector, the tool grammar and
//! the parser in the engine's order, and rustmlx must arm and reject at the same token and parse
//! the same content, reasoning and calls. Deliberate differences are listed in [`deviation`].
#![allow(clippy::unwrap_used, clippy::expect_used)]

use rustmlx::grammar::GrammarSession;
use rustmlx::grammar::vocab_trie::VocabByteTrie;
use rustmlx::json::{self, Json};
use rustmlx::serve::chat::{ThoughtProtocol, TokenStreamDecoder, bracket_think_protocol, default_stop_token_ids, harmony_protocol};
use rustmlx::serve::tools::opener::{CallOpener, TokenText, route_answer};
use rustmlx::serve::tools::{ToolChoice, ToolDef, ToolFamily, ToolStreamParser, compile_tool_grammar_with};
use rustmlx::tokenizer::Tokenizer;
use std::path::Path;

/// The models of every fixture file: the main one and the Mistral one.
fn fixture() -> Vec<(String, Json)> {
    let mut all = Vec::new();
    for file in ["tool_parity.json", "tool_parity_mistral.json", "tool_parity_gptoss.json"] {
        let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures").join(file);
        let fx = json::parse(&std::fs::read_to_string(p).unwrap()).unwrap();
        for (name, m) in fx.get("models").unwrap().as_object().unwrap() {
            all.push((name.clone(), m.clone()));
        }
    }
    all
}

fn family(name: &str) -> ToolFamily {
    match name {
        "Qwen4Xml" => ToolFamily::Qwen4Xml,
        "QwenJson" => ToolFamily::QwenJson,
        "Glm" => ToolFamily::Glm,
        "Gemma4" => ToolFamily::Gemma4,
        "DeepSeek" => ToolFamily::DeepSeek,
        "LlamaPythonTag" => ToolFamily::LlamaPythonTag,
        "MuseAtem" => ToolFamily::MuseAtem,
        "Inkling" => ToolFamily::Inkling,
        "MistralArgs" => ToolFamily::Mistral { args_tag: true },
        "MistralJson" => ToolFamily::Mistral { args_tag: false },
        "Harmony" => ToolFamily::Harmony,
        other => panic!("unknown family {other}"),
    }
}

fn hex(s: &str) -> Vec<u8> {
    (0..s.len()).step_by(2).map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap()).collect()
}

/// A byte-level BPE tokenizer holding exactly the fixture's tokens: ids `0..256` are bytes, then
/// the model's special tokens (control or user-defined, as in its vocabulary), then each
/// multi-byte ordinary piece. Returns it with the fixture piece index -> id map.
fn tokenizer(model: &Json) -> (Tokenizer, Vec<u32>) {
    use rustmlx::gguf::{ArrayValue, Header, Value};
    let direct = |x: u8| (33..=126).contains(&x) || (161..=172).contains(&x) || x >= 174;
    let byte_char = |b: u8| {
        if direct(b) { b as char } else { char::from_u32(256 + (0..b).filter(|&p| !direct(p)).count() as u32).unwrap() }
    };
    let mut tokens: Vec<String> = (0..=255u8).map(|b| byte_char(b).to_string()).collect();
    let mut types = vec![1i32; 256];
    // gpt-oss's file types all its framing tokens as control; the reference turns four of them user-defined on load
    let harmony = model.get("family").and_then(Json::as_str) == Some("Harmony");
    let kind_type = |k: i64| if k == 1 || harmony { 3 } else { 4 };
    let add = |text: String, ty: i32, tokens: &mut Vec<String>, types: &mut Vec<i32>| {
        match tokens.iter().zip(types.iter()).position(|(t, &y)| *t == text && y == ty) {
            Some(i) => i as u32,
            None => {
                tokens.push(text);
                types.push(ty);
                (tokens.len() - 1) as u32
            }
        }
    };
    for sp in model.get("vocab_specials").unwrap().as_array().unwrap() {
        let sp = sp.as_array().unwrap();
        add(sp[0].as_str().unwrap().to_string(), kind_type(sp[1].as_f64().map(|v| v as i64).unwrap()), &mut tokens, &mut types);
    }
    let mut map = Vec::new();
    for p in model.get("pieces").unwrap().as_array().unwrap() {
        let p = p.as_array().unwrap();
        let bytes = hex(p[0].as_str().unwrap());
        let kind = p[1].as_f64().map(|v| v as i64).unwrap();
        let id = if kind != 0 {
            add(String::from_utf8(bytes).unwrap(), kind_type(kind), &mut tokens, &mut types)
        } else if bytes.len() == 1 {
            u32::from(bytes[0])
        } else {
            add(bytes.iter().map(|&b| byte_char(b)).collect(), 1, &mut tokens, &mut types)
        };
        map.push(id);
    }
    let metadata = vec![
        ("tokenizer.ggml.model".into(), Value::String("gpt2".into())),
        ("tokenizer.ggml.pre".into(), Value::String("qwen2".into())),
        ("tokenizer.ggml.tokens".into(), Value::Array(ArrayValue::String(tokens))),
        ("tokenizer.ggml.token_type".into(), Value::Array(ArrayValue::I32(types))),
        ("tokenizer.ggml.merges".into(), Value::Array(ArrayValue::String(vec![]))),
    ];
    let tok = Tokenizer::from_gguf_header(&Header { version: 3, alignment: 32, metadata, tensors: vec![], data_start: 32 })
        .unwrap();
    (tok, map)
}

fn defs() -> Vec<ToolDef> {
    let p = |k: &str| json::parse(&format!(r#"{{"type":"object","properties":{{"{k}":{{"type":"string"}}}},"required":["{k}"]}}"#)).unwrap();
    vec![
        ToolDef { name: "get_time".into(), description: "Time".into(), parameters: p("tz"), strict: false },
        ToolDef { name: "get_weather".into(), description: "Weather".into(), parameters: p("city"), strict: false },
    ]
}

/// What one replay observed.
#[derive(Debug, Default)]
struct Replay {
    /// First token after which the grammar constrained the output.
    armed_at: Option<usize>,
    reject_at: Option<usize>,
    content: String,
    reasoning: String,
    calls: Vec<(String, Json)>,
}

fn replay(tok: &Tokenizer, fam: ToolFamily, gen_prompt: &str, think_template: bool, case: &Json, ids: &[u32]) -> Replay {
    let split = case.get("split").unwrap().as_bool().unwrap();
    let parallel = case.get("parallel").unwrap().as_bool().unwrap();
    let choice = match case.get("choice").unwrap().as_str().unwrap() {
        "auto" => ToolChoice::Auto,
        "required" => ToolChoice::Required,
        _ => ToolChoice::Named("get_time".into()),
    };
    let protocol = match fam {
        ToolFamily::Gemma4 => ThoughtProtocol::GemmaChannel {
            open_id: tok.added_token_id("<|channel>").unwrap(),
            close_id: tok.added_token_id("<channel|>").unwrap(),
        },
        ToolFamily::MuseAtem => ThoughtProtocol::MuseAtem {
            msg_id: tok.added_token_id("<|message|>").unwrap(),
            eot_id: tok.added_token_id("<|eot|>").unwrap(),
            eom_id: tok.added_token_id("<|eom|>"),
        },
        ToolFamily::Inkling => ThoughtProtocol::Inkling2 {
            thought_id: tok.added_token_id("<|content_thinking|>").unwrap(),
            model_id: tok.added_token_id("<|message_model|>").unwrap(),
            content_id: tok.added_token_id("<|content_text|>"),
            end_msg_id: tok.added_token_id("<|end_message|>").unwrap(),
            end_sample_id: tok.added_token_id("<|content_model_end_sampling|>"),
        },
        ToolFamily::Harmony => harmony_protocol(tok).unwrap(),
        _ => bracket_think_protocol(tok, think_template, gen_prompt)
            .unwrap_or(ThoughtProtocol::XmlThink { prefilled_open: gen_prompt.trim_end().ends_with("<think>") }),
    };
    let stops = default_stop_token_ids(tok);
    let trie = VocabByteTrie::build(tok, &stops, tok.vocab_size()).unwrap();
    let mut dec = TokenStreamDecoder::new(protocol, split, vec![]);
    let (g, act) = compile_tool_grammar_with(&defs(), &choice, fam, parallel).unwrap().unwrap();
    fam.configure_decoder(&mut dec, g.restarts());
    let forced = choice != ToolChoice::Auto;
    let mut opener = CallOpener::new(fam, tok, forced);
    let mut gs = GrammarSession::new(&g, act, false, tok.vocab_size()).unwrap();
    gs.use_external_trigger();
    gs.update_channel_gate(dec.answer_preamble_allowlist(tok), "");
    let mut parser = ToolStreamParser::new(true, fam, defs(), 1);
    let mut r = Replay::default();
    let mut emitted = String::new();
    for (i, &id) in ids.iter().enumerate() {
        let unseen = !gs.is_active();
        if gs.accept_token(&trie, id).is_err() {
            r.reject_at = Some(i);
            return r;
        }
        let out = dec.push_token(tok, &stops, id).unwrap();
        if std::env::var("PDBG").is_ok() { eprintln!("{i} {:?} r={:?} c={:?} stopped={}", tok.token_piece_bytes(id, false).map(|b| String::from_utf8_lossy(&b).to_string()), out.reasoning_delta, out.content_delta, out.stopped); }
        emitted.push_str(&out.content_delta);
        gs.update_channel_gate(dec.answer_preamble_allowlist(tok), &emitted);
        if dec.take_block_boundary() {
            parser.start_block();
        }
        let piece = tok.token_piece_bytes(id, false).unwrap();
        let message_end = dec.take_tool_message_end();
        let step = TokenText {
            sampled: Some(id),
            piece: &piece,
            reasoning: &out.reasoning_delta,
            content: &out.content_delta,
            unseen,
            message_end,
        };
        r.reasoning.push_str(&out.reasoning_delta);
        r.content.push_str(&route_answer(Some(&mut opener), Some(&mut gs), &mut parser, step).0);
        if gs.is_active() && r.armed_at.is_none() {
            r.armed_at = Some(i);
        }
    }
    let (rf, cf) = dec.finish_on_length(tok).unwrap();
    r.reasoning.push_str(&rf);
    r.content.push_str(&route_answer(Some(&mut opener), None, &mut parser, TokenText { content: &cf, ..TokenText::default() }).0);
    r.content.push_str(&parser.finish().0);
    r.calls = parser.completed_calls().iter().map(|c| (c.name.clone(), json::parse(&c.arguments_json).unwrap())).collect();
    r
}

/// Differences this server keeps on purpose (`docs/SERVE_TOOLS.md` § Known differences).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum Deviation {
    /// A forced `tool_choice` constrains the answer from its first token (the reference admits
    /// free text before the call), so arming and rejection points differ; parses still match.
    Forced,
    /// `parallel_tool_calls: false` admits one call; the reference's generic JSON grammar admits
    /// more.
    SingleCall,
    /// Muse: the reference's grammar covers the whole output from the first token and names the
    /// tool in the message header; rustmlx's arms on the call body. Both must reject a bad call,
    /// rustmlx at or after the reference's token, and neither may reject a good one.
    WholeOutput,
    /// Inkling: the reference accepts any function name and any JSON arguments;
    /// rustmlx holds the call to a declared tool and its parameters, so it rejects these.
    DeclaredOnly,
    /// Mistral: the reference's grammar is stricter about whitespace around a call and about a
    /// `[CALL_ID]` (rustmlx accepts what real Small 3.2 templates write), and its JSON list
    /// grammar needs a comma after `arguments` unless an `id` follows (a call without `id` is
    /// rejected, a trailing comma accepted). Rejection and arming are not compared; parses are,
    /// where both sides accept.
    MistralSyntax,
    /// gpt-oss: the reference arms its grammar on the message-start tokens only (a spelled-out header
    /// is text to it) and rejects an undeclared name after the trigger; rustmlx's trigger reads the
    /// header text and keeps a name its grammar rejects dormant. Parses are not compared (the
    /// reference fails the undeclared call, rustmlx returns its text).
    HarmonyTrigger,
}

/// Cases whose parse differs on purpose: the reference drops what it cannot parse (a call block
/// whose marker is spelled out, text after a call, a block without its header) and keeps
/// message-structure tokens in a thought; rustmlx keeps the text and drops the tokens.
fn lenient_parse(model: &str, name: &str) -> bool {
    match model {
        "inkling2" => matches!(
            name,
            "call_spelled" | "parallel_spelled" | "call_then_text" | "headerless" | "thought_marker_call"
        ),
        "muse" => matches!(name, "call_spelled" | "parallel_spelled" | "thought_marker_call"),
        // The reference drops a spelled-out marker and what follows (in a thought too); rustmlx
        // keeps the text.
        "ministral3" => matches!(name, "prose_mention" | "thought_mention"),
        "devstral" => name == "prose_mention",
        _ => false,
    }
}

fn name_of(case: &Json) -> &str {
    case.get("name").unwrap().as_str().unwrap()
}

fn deviation(model: &str, case: &Json, got: &Replay) -> Option<Deviation> {
    let choice = case.get("choice").unwrap().as_str().unwrap();
    let parallel = case.get("parallel").unwrap().as_bool().unwrap();
    if model == "inkling2" && matches!(name_of(case), "undeclared" | "bad_args") {
        return Some(Deviation::DeclaredOnly);
    }
    if model == "gptoss" && matches!(name_of(case), "undeclared" | "call_header_spelled") {
        return Some(Deviation::HarmonyTrigger);
    }
    let mistral = matches!(model, "ministral3" | "devstral" | "nemo" | "v03");
    if mistral
        && matches!(name_of(case), "args_spaced" | "newline_between" | "call_withid" | "call_noid" | "call_trailing_comma")
    {
        return Some(Deviation::MistralSyntax);
    }
    if choice != "auto" {
        return Some(Deviation::Forced);
    }
    if model == "muse" {
        return Some(Deviation::WholeOutput);
    }
    (!parallel && (model == "qwen3" || model == "hermes2pro") && got.reject_at.is_some()).then_some(Deviation::SingleCall)
}

fn first_armed(armed: &str) -> Option<usize> {
    armed.find('1')
}

#[test]
fn tool_calling_matches_the_reference_token_by_token() {
    let mut checked = 0;
    let mut failures = Vec::new();
    for (model, m) in &fixture() {
        let fam = family(m.get("family").unwrap().as_str().unwrap());
        let gen_prompt = m.get("generation_prompt").unwrap().as_str().unwrap();
        let (tok, map) = tokenizer(m);
        for case in m.get("cases").unwrap().as_array().unwrap() {
            let ids: Vec<u32> = case.get("ids").unwrap().as_array().unwrap().iter().map(|i| map[i.as_f64().map(|v| v as i64).unwrap() as usize]).collect();
            let label = format!(
                "{model}/{}/{}/{}{}",
                case.get("name").unwrap().as_str().unwrap(),
                case.get("choice").unwrap().as_str().unwrap(),
                if case.get("split").unwrap().as_bool().unwrap() { "split" } else { "unsplit" },
                if case.get("parallel").unwrap().as_bool().unwrap() { "" } else { "/single" },
            );
            let split = case.get("split").unwrap().as_bool().unwrap();
            if std::env::var("PDBG").is_ok_and(|v| v != label) { continue; }
            // Only the Ministral 3 Reasoning template writes `[THINK]` (Devstral shares its vocabulary).
            let got = replay(&tok, fam, gen_prompt, model == "ministral3", case, &ids);
            checked += 1;
            let want_armed = first_armed(case.get("armed").unwrap().as_str().unwrap());
            let want_reject = case.get("reject_at").unwrap().as_f64().map(|v| v as i64).filter(|&r| r >= 0).map(|r| r as usize);
            let dev = deviation(model, case, &got);
            if dev == Some(Deviation::SingleCall) {
                continue;
            }
            let mut diffs = Vec::new();
            // The reference rejects a character split over several byte tokens at its last byte.
            let partial_char = |t: &u32| std::str::from_utf8(&tok.token_piece_bytes(*t, false).unwrap()).is_err();
            let same_reject = match (got.reject_at, want_reject) {
                (Some(g), Some(w)) => g == w || (g < w && ids[g..w].iter().all(partial_char)),
                (g, w) => g == w,
            };
            if dev == Some(Deviation::DeclaredOnly) && got.reject_at.is_none() {
                diffs.push("a call to an undeclared tool or with bad arguments was not rejected".into());
            }
            // A spelled-out marker is text to the reference's token grammar, which rejects it;
            // rustmlx's byte grammar cannot tell the spelling.
            if dev == Some(Deviation::WholeOutput)
                && !name_of(case).ends_with("spelled")
                && (got.reject_at.is_some() != want_reject.is_some()
                    || got.reject_at.zip(want_reject).is_some_and(|(g, w)| g < w))
            {
                diffs.push(format!("reject at {:?}, reference {want_reject:?}", got.reject_at));
            }
            // Mistral syntax kept on purpose: spaces and newlines around a call, a `[CALL_ID]`
            // and a call without `id` are accepted; a trailing comma is not.
            if dev == Some(Deviation::MistralSyntax) {
                let rejected = got.reject_at.is_some();
                if name_of(case) == "call_trailing_comma" {
                    if !rejected {
                        diffs.push("a trailing comma after `arguments` was accepted".into());
                    }
                } else if rejected {
                    diffs.push(format!("valid Mistral syntax rejected at {:?}", got.reject_at));
                }
            }
            if dev.is_none() && !same_reject {
                diffs.push(format!("reject at {:?}, reference {want_reject:?}", got.reject_at));
            }
            // Arming is compared up to the first rejection (both stop there).
            // v0.3's template arms the reference on the text `[TOOL_CALLS] ` (a space after the
            // marker), a token later than rustmlx's arming on the marker token itself.
            let want_armed = if model == "v03" { want_armed.map(|a| a.saturating_sub(1)) } else { want_armed };
            if dev.is_none()
                && !(model == "v03" && want_armed.is_none() && got.armed_at.is_some())
                && got.armed_at != want_armed
                && (want_reject.is_none() || want_armed.is_some_and(|a| Some(a + usize::from(model == "v03")) < want_reject))
            {
                diffs.push(format!("armed at {:?}, reference {want_armed:?}", got.armed_at));
            }
            let parsed = case.get("parsed").unwrap();
            // Under a forced choice, a reply that is only calls in the reference (reasoning
            // split) must come out the same here: no rejection, same parse.
            let ref_call_only = parsed.get("error").is_none()
                && !parsed.get("calls").unwrap().as_array().unwrap().is_empty()
                && parsed.get("content").unwrap().as_str().unwrap().trim().is_empty();
            if dev == Some(Deviation::Forced) && split && ref_call_only && got.reject_at.is_some() && want_reject.is_none() {
                diffs.push(format!("forced call rejected at {:?}", got.reject_at));
            }
            if want_reject.is_none() && got.reject_at.is_none() {
                if parsed.get("error").is_some() {
                    // The reference fails the request (HTTP 500); rustmlx returns the text as
                    // content, or the calls when only the call count broke `parallel_tool_calls`.
                    let single = !case.get("parallel").unwrap().as_bool().unwrap();
                    if !got.calls.is_empty() && !(single && got.calls.len() > 1) {
                        diffs.push(format!("reference failed to parse, rustmlx parsed {:?}", got.calls));
                    }
                } else {
                    let mut want_content = parsed.get("content").unwrap().as_str().unwrap().to_string();
                    let has_calls = !parsed.get("calls").unwrap().as_array().unwrap().is_empty();
                    if fam == ToolFamily::LlamaPythonTag && has_calls {
                        // The reference leaves `<|python_tag|>` in the content of a parsed call.
                        want_content = want_content.replace("<|python_tag|>", "");
                    }
                    if !split && gen_prompt.trim_end().ends_with("<think>") {
                        // Unsplit reasoning: the reference repeats the prompt's opening `<think>`
                        // at the start of the content; rustmlx streams only generated text.
                        want_content = want_content.trim_start().trim_start_matches("<think>").to_string();
                    }
                    if !split && fam == ToolFamily::Harmony {
                        // Unsplit reasoning: the reference keeps the analysis message's framing in
                        // the content; rustmlx drops it.
                        want_content = want_content.replace("<|channel|>analysis<|message|>", "").replace("<|end|>", "");
                    }
                    if !split && fam == ToolFamily::Gemma4 {
                        // Unsplit reasoning: the reference keeps Gemma's channel tags in the
                        // content; rustmlx drops them.
                        want_content = want_content.replace("<|channel>thought\n", "").replace("<channel|>", "");
                    }
                    let want_calls: Vec<(String, Json)> = parsed
                        .get("calls")
                        .unwrap()
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|c| {
                            let c = c.as_array().unwrap();
                            (c[0].as_str().unwrap().to_string(), json::parse(c[1].as_str().unwrap()).unwrap())
                        })
                        .collect();
                    // A forced grammar makes a call of what the reference leaves as text.
                    let forced_calls = dev == Some(Deviation::Forced) && want_calls.is_empty();
                    let want_reasoning = parsed.get("reasoning").unwrap().as_str().unwrap();
                    if lenient_parse(model, name_of(case)) {
                        continue;
                    }
                    // Unsplit Inkling text: the reference keeps the thought block's tokens.
                    let want_content = if split || fam != ToolFamily::Inkling {
                        want_content
                    } else {
                        want_content.replace("<|content_thinking|>", "").replace("<|end_message|>", "")
                    };
                    // gpt-oss: a second message of the same kind follows a blank line here, not glued on
                    let unglue = |s: &str| if fam == ToolFamily::Harmony { s.replace("\n\n", "") } else { s.to_string() };
                    if unglue(&got.content).trim() != want_content.trim() && !forced_calls {
                        diffs.push(format!("content {:?}, reference {want_content:?}", got.content));
                    }
                    if unglue(&got.reasoning).trim() != want_reasoning.trim() {
                        diffs.push(format!("reasoning {:?}, reference {want_reasoning:?}", got.reasoning));
                    }
                    // A spelled-out marker has no grammar to hold `parallel_tool_calls: false`
                    // to one call; the reference keeps only the first.
                    let one_call_cap = !case.get("parallel").unwrap().as_bool().unwrap()
                        && matches!(model.as_str(), "ministral3" | "devstral" | "nemo" | "v03")
                        && name_of(case).ends_with("spelled")
                        && want_calls.len() == 1
                        && got.calls.starts_with(&want_calls);
                    if got.calls != want_calls && !forced_calls && !one_call_cap {
                        diffs.push(format!("calls {:?}, reference {want_calls:?}", got.calls));
                    }
                }
            }
            if !diffs.is_empty() {
                failures.push(format!("{label}: {}", diffs.join("; ")));
            }
        }
    }
    assert!(checked > 700, "only {checked} cases");
    assert!(failures.is_empty(), "{} of {checked} cases differ:\n{}", failures.len(), failures.join("\n"));
}
