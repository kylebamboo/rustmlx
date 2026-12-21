//! Family detection, in-band token survival, template polyfills, real-model checks, and the
//! Nemotron / Jinja `tool_calls[].function.arguments` string-arguments retry path.

use super::{
    DS_CALL_BEGIN, DS_CALLS_BEGIN, KIMI_ARG, KIMI_CALL_BEGIN, KIMI_CALL_END, KIMI_CALLS_BEGIN, KIMI_CALLS_END, common,
    synthetic_tok, synthetic_tok_with, tool_request,
};
use rustmlx::grammar::VocabByteTrie;
use rustmlx::json;
use rustmlx::serve::chat::{ChatRenderConfig, ThoughtProtocol, TokenStreamDecoder, default_stop_token_ids, parse_messages};
use rustmlx::serve::tools::{ToolChoice, ToolFamily, compile_tool_grammar, parse_tools_and_choice, template_mentions_tools};
use rustmlx::tokenizer::Tokenizer;

const NO_TOOLS_TEMPLATE: &str =
    "{% for m in messages %}<|{{ m.role }}|>{{ m.content }}\n{% endfor %}{% if add_generation_prompt %}<|assistant|>{% endif %}";

const NEMOTRON_TEMPLATE: &str = include_str!("../fixtures/nemotron_h_chat_template.jinja");

#[test]
fn family_detection_from_special_tokens() {
    let cases: &[(&[&str], ToolFamily)] = &[
        (&["<|tool_call>", "<tool_call|>", "<|im_start|>"], ToolFamily::Gemma4),
        (&[DS_CALLS_BEGIN, "<|im_start|>", "<tool_call>"], ToolFamily::DeepSeek),
        (&["<｜User｜>", "<｜Assistant｜>", "<tool_call>"], ToolFamily::DeepSeek),
        (&[KIMI_CALLS_BEGIN, KIMI_CALL_BEGIN, "<|start_header_id|>"], ToolFamily::Kimi),
        (&["<arg_key>", "<arg_value>", "<tool_call>"], ToolFamily::Glm),
        (&["[TOOL_CALLS]", "[ARGS]"], ToolFamily::Mistral { args_tag: true }),
        (&["[TOOL_CALLS]"], ToolFamily::Mistral { args_tag: false }),
        (&["<|im_start|>", "<|start_header_id|>", "<|python_tag|>"], ToolFamily::LlamaPythonTag),
        (&["<|start_header_id|>"], ToolFamily::LlamaPythonTag),
        (&["<|im_start|>"], ToolFamily::QwenJson),
        (&["<tool_call>"], ToolFamily::QwenJson),
        (&["<s>"], ToolFamily::Generic),
    ];
    for (toks, want) in cases {
        assert_eq!(ToolFamily::detect(&synthetic_tok(toks), false), *want, "{toks:?}");
    }
    assert_eq!(ToolFamily::detect(&synthetic_tok(&["[TOOL_CALLS]"]), true), ToolFamily::Qwen4Xml);
    // Hermes 3: Llama-3 vocabulary, ChatML template with `<tool_call>` JSON calls.
    let hermes = synthetic_tok_with(
        &["<|im_start|>", "<|start_header_id|>", "<|python_tag|>"],
        Some("{% for m in messages %}<|im_start|>{{ m.role }}{% endfor %}<tool_call>"),
    );
    assert_eq!(ToolFamily::detect(&hermes, false), ToolFamily::QwenJson);
    let plain = synthetic_tok_with(&["<s>"], Some("{% if tools %}{{ tools }}{% endif %}"));
    assert_eq!(ToolFamily::detect(&plain, false), ToolFamily::QwenJson);
    assert!(template_mentions_tools("{% if tools %}x{% endif %}"));
    assert!(!template_mentions_tools("{{ message.tool_calls }} {{ my_tools_x }}"));
}

#[test]
fn in_band_tool_tokens_survive_decoding_and_reach_the_grammar_trie() {
    let tok = synthetic_tok(&["[TOOL_CALLS]", "[ARGS]", "<|observation|>", "</s>"]);
    let stops = default_stop_token_ids(&tok);
    assert!(stops.contains(&258), "<|observation|> must stop");
    let mut dec = TokenStreamDecoder::new(ThoughtProtocol::XmlThink { prefilled_open: false }, false, vec![]);
    let mut content = String::new();
    for id in [256, u32::from(b't'), 257, u32::from(b'{'), u32::from(b'}')] {
        content.push_str(&dec.push_token(&tok, &stops, id).unwrap().content_delta);
    }
    assert_eq!(content, "[TOOL_CALLS]t[ARGS]{}");
    let trie = VocabByteTrie::build(&tok, &stops, 260).unwrap();
    assert_eq!(trie.bytes_of_token(256), b"[TOOL_CALLS]");
    assert_eq!(trie.bytes_of_token(257), b"[ARGS]");

    // Kimi's section and call tokens are control tokens that must survive decoding too
    let tok = synthetic_tok(&[KIMI_CALLS_BEGIN, KIMI_CALL_BEGIN, KIMI_ARG, KIMI_CALL_END, KIMI_CALLS_END]);
    let stops = default_stop_token_ids(&tok);
    let mut dec = TokenStreamDecoder::new(ThoughtProtocol::XmlThink { prefilled_open: false }, false, vec![]);
    let mut content = String::new();
    for id in [256, 257, u32::from(b'f'), 258, u32::from(b'{'), u32::from(b'}'), 259, 260] {
        content.push_str(&dec.push_token(&tok, &stops, id).unwrap().content_delta);
    }
    assert_eq!(content, format!("{KIMI_CALLS_BEGIN}{KIMI_CALL_BEGIN}f{KIMI_ARG}{{}}{KIMI_CALL_END}{KIMI_CALLS_END}"));
}

#[test]
fn templates_without_tools_get_a_polyfilled_declaration_and_history() {
    let tok = synthetic_tok(&["<s>"]);
    let req = tool_request();
    let msgs = parse_messages(&req).unwrap();
    let (defs, choice) = parse_tools_and_choice(&req).unwrap();
    let cfg = ChatRenderConfig::build(&tok, false, true, Some(NO_TOOLS_TEMPLATE), None).unwrap();
    assert!(!cfg.default_tools_aware);
    let family = ToolFamily::detect(&tok, false);
    assert_eq!(family, ToolFamily::Generic);
    let enc = cfg.encode_openai_request(&tok, &req, &msgs, &defs, &choice, family, false).unwrap();
    let text = tok.decode(&enc.tokens, false).unwrap();
    assert!(text.starts_with("<|system|>Be brief.\n\n# Tools"), "{text}");
    assert!(text.contains("\"name\":\"get_time\""), "{text}");
    assert!(text.contains("<tool_call>\n{\"name\": \"get_time\", \"arguments\": {\"tz\":\"UTC\"}}\n</tool_call>"), "{text}");
    assert!(text.contains("<|user|><tool_response>\n12:00\n</tool_response>"), "{text}");

    // A template that reads `tools` is left alone.
    let aware = "{% if tools %}TOOLS{% endif %}{% for m in messages %}<|{{ m.role }}|>{{ m.content }}{% endfor %}";
    let cfg = ChatRenderConfig::build(&tok, false, true, Some(aware), None).unwrap();
    let enc = cfg.encode_openai_request(&tok, &req, &msgs, &defs, &choice, family, false).unwrap();
    let text = tok.decode(&enc.tokens, false).unwrap();
    assert!(text.starts_with("TOOLS<|system|>Be brief.<|user|>"), "{text}");
}

#[test]
fn real_models_detect_their_native_family_and_render_tool_requests() {
    let ggufs: &[(&str, bool, ToolFamily)] = &[
        ("Gemma-4-GGUF/gemma-4-26B-A4B-it-Q4_0.gguf", false, ToolFamily::Gemma4),
        ("GLM-4.7-Flash-GGUF/GLM-4.7-Flash-UD-Q4_K_XL.gguf", false, ToolFamily::Glm),
        ("Qwen3-8B-GGUF/Qwen3-8B-Q4_K_M.gguf", false, ToolFamily::QwenJson),
        ("Muse-Glimmer-30B-GGUF/Muse-Glimmer-30B-Q4_K_M.gguf", false, ToolFamily::MuseAtem),
        ("Inkling-2-Mini-GGUF/Inkling-2-Mini-Q8_0.gguf", false, ToolFamily::Inkling),
        (
            "Llama-4-Scout-17B-16E-Instruct-GGUF/IQ4_XS/Llama-4-Scout-17B-16E-Instruct-IQ4_XS-00001-of-00002.gguf",
            false,
            ToolFamily::LlamaPythonTag,
        ),
    ];
    let req = tool_request();
    let msgs = parse_messages(&req).unwrap();
    let (defs, choice) = parse_tools_and_choice(&req).unwrap();
    let mut toks: Vec<(String, Tokenizer, bool, ToolFamily)> = Vec::new();
    for &(path, q4, fam) in ggufs {
        if let Some(resolved) = common::local_model(path) {
            let g = rustmlx::gguf::Gguf::open(&resolved, rustmlx::Device::Cpu).unwrap();
            toks.push((path.into(), Tokenizer::from_gguf(&g).unwrap(), q4, fam));
        }
    }
    if let Some(ds) = common::local_model("DeepSeek-R1-Distill-Qwen-7B/tokenizer.json") {
        toks.push((ds.display().to_string(), Tokenizer::from_file(&ds).unwrap(), false, ToolFamily::DeepSeek));
    }
    for (path, tok, q4, want) in &toks {
        assert_eq!(ToolFamily::detect(tok, *q4), *want, "{path}");
        let cfg = ChatRenderConfig::build(tok, *q4, true, None, None).unwrap();
        let enc = cfg.encode_openai_request(tok, &req, &msgs, &defs, &choice, *want, false).unwrap();
        let text = tok.decode(&enc.tokens, false).unwrap();
        assert!(text.contains("get_time"), "{path}: tools not declared:\n{text}");
        match want {
            ToolFamily::Gemma4 => assert!(text.contains("<|tool_call>call:get_time{tz:<|\"|>UTC<|\"|>}<tool_call|>"), "{text}"),
            ToolFamily::Glm => assert!(text.contains("<tool_call>get_time<arg_key>tz</arg_key><arg_value>UTC</arg_value></tool_call>"), "{text}"),
            ToolFamily::MuseAtem => assert!(
                text.contains("to=get_time<|message|><atem:function_calls>\n<atem:invoke name=\"get_time\">\n<atem:parameter name=\"tz\">UTC</atem:parameter>"),
                "{text}"
            ),
            ToolFamily::Inkling => {
                assert!(text.contains("get_time<|content_invoke_tool_json|>{\"name\":\"get_time\",\"args\":{\"tz\":\"UTC\"}}"), "{text}");
            }
            ToolFamily::DeepSeek => {
                assert!(!cfg.default_tools_aware, "{path}");
                assert!(text.contains("## Tools") && text.contains(DS_CALL_BEGIN), "{text}");
            }
            _ => {}
        }
        assert!(compile_tool_grammar(&defs, &ToolChoice::Required, *want).unwrap().is_some(), "{path}");
    }
}

fn nemotron_tok(template: &str) -> Tokenizer {
    synthetic_tok_with(&["<|im_start|>", "<|im_end|>", "<think>", "</think>", "<tool_call>", "</tool_call>"], Some(template))
}

fn nemotron_call_request(args_json_literal: &str) -> rustmlx::json::Json {
    json::parse(&format!(
        r#"{{"messages":[
            {{"role":"system","content":"Be brief."}},
            {{"role":"user","content":"Run ls."}},
            {{"role":"assistant","content":null,"tool_calls":[{{"id":"c1","type":"function","function":{{"name":"shell","arguments":{args_json_literal}}}}}]}},
            {{"role":"tool","tool_call_id":"c1","content":"ok"}},
            {{"role":"user","content":"Done?"}}
        ],"tools":[{{"type":"function","function":{{"name":"shell","parameters":{{"type":"object","properties":{{"cmd":{{"type":"string"}}}}}}}}}}]}}"#
    ))
    .unwrap()
}

/// The Nemotron template iterates `call.function.arguments | items`: valid JSON-object strings,
/// empty/whitespace-only strings (treated as `{}`), and already-object arguments all render on
/// the first `canon(true)` pass.
#[test]
fn nemotron_tool_call_arguments_parse_json_strings_and_empty_strings() {
    let tok = nemotron_tok(NEMOTRON_TEMPLATE);
    let cfg = ChatRenderConfig::build(&tok, false, true, None, None).unwrap();
    assert!(cfg.default_nemotron);

    // Non-empty JSON-object string arguments -> parsed to Map and rendered as <parameter=...> tags.
    let req = nemotron_call_request(r#""{\"cmd\":\"ls -la\",\"n\":2}""#);
    let msgs = parse_messages(&req).unwrap();
    let (defs, choice) = parse_tools_and_choice(&req).unwrap();
    let enc = cfg.encode_openai_request(&tok, &req, &msgs, &defs, &choice, ToolFamily::Qwen4Xml, false).unwrap();
    let text = tok.decode(&enc.tokens, false).unwrap();
    assert!(
        text.contains("<tool_call>\n<function=shell>\n<parameter=cmd>\nls -la\n</parameter>\n<parameter=n>\n2\n</parameter>\n</function>\n</tool_call>"),
        "{text}"
    );
    assert!(enc.system_prefix_len > 0 && enc.system_prefix_len < enc.tokens.len());

    // Empty / whitespace-only string arguments -> parsed to empty Map `{}` (no parameters).
    for empty in [r#""""#, r#""   ""#, r#"{}"#] {
        let req = nemotron_call_request(empty);
        let msgs = parse_messages(&req).unwrap();
        let (defs, choice) = parse_tools_and_choice(&req).unwrap();
        let enc = cfg.encode_openai_request(&tok, &req, &msgs, &defs, &choice, ToolFamily::Qwen4Xml, false).unwrap();
        let text = tok.decode(&enc.tokens, false).unwrap();
        assert!(text.contains("<tool_call>\n<function=shell>\n</function>\n</tool_call>"), "args={empty}: {text}");
    }
}

/// Exercises `ChatRenderConfig::render_and_encode`'s string-arguments retry path
/// (`Err(first_err) if had_arg_strings => canon(false)`): when a Nemotron-style template requires
/// `call.function.arguments` to remain a JSON string (calling `.strip()` / rejecting a mapping),
/// the first pass with `canon(true)` fails, and the retry with `canon(false)` succeeds and keeps
/// `system_prefix_len` valid.
#[test]
fn nemotron_string_arguments_retry_path_recovers_when_template_requires_strings() {
    let string_only_nemotron = r#"{%- set _ = enable_thinking if enable_thinking is defined else true -%}
{%- set _ = truncate_history_thinking if truncate_history_thinking is defined else true -%}
{%- if tools -%}<tools>{{ tools | tojson }}</tools>{%- endif -%}
{%- for m in messages -%}
<|im_start|>{{ m.role }}
{{ m.content }}
{%- for call in m.tool_calls or [] -%}
{%- if call.function.arguments is not string -%}{{ raise_exception('expected raw string arguments') }}{%- endif -%}
<tool_call>{{ call.function.name }}:{{ call.function.arguments.strip() }}</tool_call>
{%- endfor -%}<|im_end|>
{%- endfor -%}<|im_start|>assistant
<think>
"#;
    let tok = nemotron_tok(string_only_nemotron);
    let cfg = ChatRenderConfig::build(&tok, false, true, None, None).unwrap();
    assert!(cfg.default_nemotron);

    // Valid JSON-object string: `canon(true)` parses it into a Map, first render raises
    // `'expected raw string arguments'`, retry with `canon(false)` restores the raw string.
    let req = nemotron_call_request(r#""  {\"cmd\":\"ls\"}  ""#);
    let msgs = parse_messages(&req).unwrap();
    let (defs, choice) = parse_tools_and_choice(&req).unwrap();
    let enc = cfg.encode_openai_request(&tok, &req, &msgs, &defs, &choice, ToolFamily::Qwen4Xml, false).unwrap();
    let text = tok.decode(&enc.tokens, false).unwrap();
    assert!(text.contains(r#"<tool_call>shell:{"cmd":"ls"}</tool_call>"#), "{text}");
    assert!(enc.system_prefix_len > 0 && enc.system_prefix_len < enc.tokens.len());

    // Empty string also triggers `had_arg_strings == true` (`canon(true)` turns it into `{}`),
    // fails the `is string` guard, and recovers via `canon(false)` back to `""`.
    let req_empty = nemotron_call_request(r#""""#);
    let msgs = parse_messages(&req_empty).unwrap();
    let (defs, choice) = parse_tools_and_choice(&req_empty).unwrap();
    let enc = cfg.encode_openai_request(&tok, &req_empty, &msgs, &defs, &choice, ToolFamily::Qwen4Xml, false).unwrap();
    let text = tok.decode(&enc.tokens, false).unwrap();
    assert!(text.contains("<tool_call>shell:</tool_call>"), "{text}");
}

/// Edge cases on the string-arguments canonicalization & retry path:
/// 1. Malformed or non-object JSON strings are left as `Value::Str` (`had_arg_strings == false`):
///    mapping-expecting Nemotron templates error cleanly without panicking, while string-expecting
///    templates preserve the raw text verbatim.
/// 2. When both the `canon(true)` pass and the `canon(false)` retry fail, the error from the
///    first pass (`first_err`) is surfaced.
#[test]
fn nemotron_string_arguments_malformed_and_double_failure_edge_cases() {
    // 1a. Malformed JSON string & non-object JSON string on mapping-expecting Nemotron template -> clean Err.
    let map_tok = nemotron_tok(NEMOTRON_TEMPLATE);
    let map_cfg = ChatRenderConfig::build(&map_tok, false, true, None, None).unwrap();
    for bad in [r#""{not valid json""#, r#""[1, 2, 3]""#, r#""42""#] {
        let req = nemotron_call_request(bad);
        let msgs = parse_messages(&req).unwrap();
        let (defs, choice) = parse_tools_and_choice(&req).unwrap();
        let err = map_cfg
            .encode_openai_request(&map_tok, &req, &msgs, &defs, &choice, ToolFamily::Qwen4Xml, false)
            .err()
            .unwrap();
        assert!(format!("{err:?}").contains("items"), "args={bad}: unexpected err {err:?}");
    }

    // 1b. Malformed JSON string on string-expecting template -> preserved verbatim on first pass.
    let str_tpl = r#"{%- set _ = enable_thinking if enable_thinking is defined else true -%}
{%- set _ = truncate_history_thinking if truncate_history_thinking is defined else true -%}
{%- if tools -%}<tools>{{ tools | tojson }}</tools>{%- endif -%}
{%- for m in messages -%}<|im_start|>{{ m.role }}
{%- for call in m.tool_calls or [] -%}<tool_call>{{ call.function.arguments }}</tool_call>{%- endfor -%}<|im_end|>
{%- endfor -%}"#;
    let str_tok = nemotron_tok(str_tpl);
    let str_cfg = ChatRenderConfig::build(&str_tok, false, true, None, None).unwrap();
    let req = nemotron_call_request(r#""{truncated""#);
    let msgs = parse_messages(&req).unwrap();
    let (defs, choice) = parse_tools_and_choice(&req).unwrap();
    let enc = str_cfg.encode_openai_request(&str_tok, &req, &msgs, &defs, &choice, ToolFamily::Qwen4Xml, false).unwrap();
    let text = str_tok.decode(&enc.tokens, false).unwrap();
    assert!(text.contains("<tool_call>{truncated</tool_call>"), "{text}");

    // 2. Both `canon(true)` (Map) and retry `canon(false)` (String) fail -> `first_err` wins.
    let double_fail_tpl = r#"{%- set _ = enable_thinking if enable_thinking is defined else true -%}
{%- set _ = truncate_history_thinking if truncate_history_thinking is defined else true -%}
{%- if tools -%}<tools>{{ tools | tojson }}</tools>{%- endif -%}
{%- for m in messages -%}{%- for call in m.tool_calls or [] -%}
{%- if call.function.arguments is mapping -%}{{ raise_exception('FIRST_PASS_MAP_ERROR') }}
{%- else -%}{{ raise_exception('RETRY_STRING_ERROR') }}{%- endif -%}
{%- endfor -%}{%- endfor -%}<tool_call>"#;
    let df_tok = nemotron_tok(double_fail_tpl);
    let df_cfg = ChatRenderConfig::build(&df_tok, false, true, None, None).unwrap();
    let req = nemotron_call_request(r#""{\"cmd\":\"ls\"}""#);
    let msgs = parse_messages(&req).unwrap();
    let (defs, choice) = parse_tools_and_choice(&req).unwrap();
    let err = df_cfg
        .encode_openai_request(&df_tok, &req, &msgs, &defs, &choice, ToolFamily::Qwen4Xml, false)
        .err()
        .unwrap();
    let err_msg = format!("{err:?}");
    assert!(err_msg.contains("FIRST_PASS_MAP_ERROR"), "expected first_err, got {err_msg}");
    assert!(!err_msg.contains("RETRY_STRING_ERROR"), "retry error leaked: {err_msg}");
}
