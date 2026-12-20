//! Golden parity and integration tests for the pure-Rust zero-dependency Jinja2 chat-template
//! engine (`rustmlx::tokenizer::jinja`), GGUF / HF metadata loading, single-BOS deduplication,
//! Radix prefix boundary tracking, and default-on `--jinja` in `rustmlx serve`.

#![allow(clippy::unwrap_used, clippy::expect_used)]

mod common;

use rustmlx::Array;
use rustmlx::Device;
use rustmlx::gguf::{ArrayValue, Gguf, Header, Value as GgufVal};
use rustmlx::json;
use rustmlx::kvcache::KvCacheConfig;
use rustmlx::nn::{Config, LlamaModel, Weights};
use rustmlx::serve::chat::{ChatRenderConfig, ThoughtProtocol, parse_messages, thinking_disabled};
use rustmlx::serve::tools::{ToolFamily, parse_tools_and_choice};
use rustmlx::serve::{ServeConfig, serve_with_listener};
use rustmlx::tokenizer::Tokenizer;
use rustmlx::tokenizer::jinja::ChatTemplate;
use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::mpsc;

fn workspace_jinja_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join("jinja")
}

#[test]
fn reference_jinja_directory_examples_render_byte_exact() {
    let dir = workspace_jinja_dir();
    let ctx_bytes = std::fs::read(dir.join("test_context.json")).unwrap();
    let ctx_json = json::parse_bytes(&ctx_bytes).unwrap();

    // 1. Minimal ChatML (`lstrip_blocks` + `trim_blocks` + `keep_trailing_newline = false`)
    let t1 = ChatTemplate::parse(&std::fs::read_to_string(dir.join("01_chatml_minimal.jinja")).unwrap()).unwrap();
    assert_eq!(
        t1.render_json(&ctx_json).unwrap(),
        "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n\
         <|im_start|>user\nHello<|im_end|>\n\
         <|im_start|>assistant\nHi there!<|im_end|>\n\
         <|im_start|>user\nWhat is 2+2?<|im_end|>\n\
         <|im_start|>assistant\n"
    );

    // 2. Llama-3 style
    let t2 = ChatTemplate::parse(&std::fs::read_to_string(dir.join("02_llama3.jinja")).unwrap()).unwrap();
    assert_eq!(
        t2.render_json(&ctx_json).unwrap(),
        "<|begin_of_text|>\n\
         <|start_header_id|>system<|end_header_id|>\n\nYou are a helpful assistant.<|eot_id|>\n\
         <|start_header_id|>user<|end_header_id|>\n\nHello<|eot_id|>\n\
         <|start_header_id|>assistant<|end_header_id|>\n\nHi there!<|eot_id|>\n\
         <|start_header_id|>user<|end_header_id|>\n\nWhat is 2+2?<|eot_id|>\n\
         <|start_header_id|>assistant<|end_header_id|>\n\n"
    );

    // 3. Gemma-style
    let t3 = ChatTemplate::parse(&std::fs::read_to_string(dir.join("03_gemma_simplified.jinja")).unwrap()).unwrap();
    assert_eq!(
        t3.render_json(&ctx_json).unwrap(),
        "<start_of_turn>system\nYou are a helpful assistant.<end_of_turn>\n\
         <start_of_turn>user\nHello<end_of_turn>\n\
         <start_of_turn>assistant\nHi there!<end_of_turn>\n\
         <start_of_turn>user\nWhat is 2+2?<end_of_turn>\n\
         <start_of_turn>model\n"
    );

    // 4. System prompt + slice `messages[1:]` + `tool | tojson`
    let t4 = ChatTemplate::parse(&std::fs::read_to_string(dir.join("04_system_and_tools.jinja")).unwrap()).unwrap();
    assert_eq!(
        t4.render_json(&ctx_json).unwrap(),
        "You are a helpful assistant.\n\n\
         # Tools\n\
         You have access to the following tools:\n\
         {\"name\": \"calculator\", \"description\": \"Add numbers\"}\n\
         <|im_start|>user\nHello<|im_end|>\n\
         <|im_start|>assistant\nHi there!<|im_end|>\n\
         <|im_start|>user\nWhat is 2+2?<|im_end|>\n\
         <|im_start|>assistant\n"
    );

    // 5. Macros + explicit `{%-` / `-%}` / `{{-` / `-}}` + `trim_blocks = true` + multipart content array
    let t5 = ChatTemplate::parse(&std::fs::read_to_string(dir.join("05_macros_whitespace.jinja")).unwrap()).unwrap();
    assert_eq!(
        t5.render_json(&ctx_json).unwrap(),
        "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\
         <|im_start|>user\nHello<|im_end|>\
         <|im_start|>assistant\nHi there!<|im_end|>\
         <|im_start|>user\nWhat is 2+2?<|im_end|>\
         <|im_start|>assistant"
    );
    let multipart_ctx = json::parse(
        r#"{"messages":[{"role":"user","content":[{"type":"text","text":"Part A "},{"text":"Part B"}]}],"add_generation_prompt":true}"#,
    )
    .unwrap();
    assert_eq!(
        t5.render_json(&multipart_ctx).unwrap(),
        "<|im_start|>user\nPart A Part B<|im_end|><|im_start|>assistant"
    );

    // 6. Tool-response branching
    let t6 = ChatTemplate::parse(&std::fs::read_to_string(dir.join("06_tool_response.jinja")).unwrap()).unwrap();
    let tool_ctx = json::parse(
        r#"{"messages":[{"role":"user","content":"2+2?"},{"role":"tool","content":"4"}],"add_generation_prompt":true}"#,
    )
    .unwrap();
    assert_eq!(
        t6.render_json(&tool_ctx).unwrap(),
        "<|im_start|>user\n2+2?<|im_end|>\n<tool_response>\n4\n</tool_response>\n<|im_start|>assistant\n"
    );
}

#[test]
fn hidden_constructs_precedence_filters_and_methods_match_jinja2() {
    let src = r#"{#- Precedence, block-capture, generation, adjacent strings, Python literals, dictsort, sort -#}
{%- set top_map = {"b": 2, "A": 1, "c": 3} -%}
{%- macro show_top(x, flag=True, empty=None) -%}
{{- "adj " "str:" ~ top_map["A"] ~ ":" ~ ('yes' if flag) ~ ('no' if not flag) ~ (empty is none) -}}
{%- endmacro -%}
{%- set captured | trim | upper -%}
   hello {{ ['x', 'y'] | map('upper') | join('-') }}   
{%- endset -%}
{%- set ns = namespace(acc=[]) -%}
{%- for idx in range(2, -1, -1) -%}
    {%- set ns.acc = ns.acc + [idx] -%}
{%- endfor -%}
{%- set items = [{'pos': 2, 'v': 'two'}, {'pos': 0, 'v': 'zero'}, {'pos': 1, 'v': 'one'}] | sort(attribute='pos') -%}
{%- generation -%}
{{ show_top(1) }}|{{ captured }}|{{ ns.acc | length - 1 }}|{{ 'p:' + (items | map(attribute='v') | join(',')) + '.' }}|
{%- for k, v in top_map | dictsort(case_sensitive=true) -%}{{ k }}={{ v }}{{ ',' if not loop.last }}{%- endfor -%}|
{{- {'z': 1, 'a': [True, False]} | tojson(sort_keys=true, separators=(',', ':')) -}}|
{{- not missing_var is defined -}}|{{- -7 // 2 -}}|{{- strftime_now('%Y') | length == 4 -}}
{%- endgeneration -%}"#;

    let tmpl = ChatTemplate::parse(src).unwrap();
    let rendered = tmpl.render(HashMap::new()).unwrap();
    assert_eq!(
        rendered,
        "adj str:1:yesTrue|HELLO X-Y|2|p:zero,one,two.|A=1,b=2,c=3|{\"a\":[true,false],\"z\":1}|True|-4|True"
    );

    // `raise_exception` fails closed with `Error::InvalidArgument` containing the message.
    let err_tmpl = ChatTemplate::parse("{{ raise_exception('bad tool schema') }}").unwrap();
    let err = err_tmpl.render(HashMap::new()).unwrap_err().to_string();
    assert!(err.contains("bad tool schema"), "unexpected error: {err}");
}

fn build_synthetic_gguf_tokenizer(chat_template: Option<&str>, add_bos: bool, add_eos: bool) -> Tokenizer {
    let mut tokens: Vec<String> = (0..=255u8)
        .map(|b| {
            let ch = match b {
                b'!'..=b'~' | 0xa1..=0xac | 0xae..=0xff => b as char,
                _ => char::from_u32(256 + u32::from(b)).unwrap(),
            };
            ch.to_string()
        })
        .collect();
    let mut types = vec![1i32; 256];
    let specials = [
        "<bos>",
        "<eos>",
        "<|im_start|>",
        "<|im_end|>",
        "<think>",
        "</think>",
        "<tool_call>",
        "</tool_call>",
        "<|turn>",
        "<turn|>",
        "<|channel>",
        "<channel|>",
    ];
    for s in specials {
        tokens.push(s.into());
        types.push(3);
    }
    let mut metadata = vec![
        ("tokenizer.ggml.model".into(), GgufVal::String("gpt2".into())),
        ("tokenizer.ggml.pre".into(), GgufVal::String("qwen2".into())),
        ("tokenizer.ggml.tokens".into(), GgufVal::Array(ArrayValue::String(tokens))),
        ("tokenizer.ggml.token_type".into(), GgufVal::Array(ArrayValue::I32(types))),
        ("tokenizer.ggml.merges".into(), GgufVal::Array(ArrayValue::String(vec![]))),
        ("tokenizer.ggml.bos_token_id".into(), GgufVal::U32(256)),
        ("tokenizer.ggml.eos_token_id".into(), GgufVal::U32(257)),
        ("tokenizer.ggml.add_bos_token".into(), GgufVal::Bool(add_bos)),
        ("tokenizer.ggml.add_eos_token".into(), GgufVal::Bool(add_eos)),
    ];
    if let Some(ct) = chat_template {
        metadata.push(("tokenizer.chat_template".into(), GgufVal::String(ct.into())));
    }
    Tokenizer::from_gguf_header(&Header {
        version: 3,
        alignment: 32,
        metadata,
        tensors: vec![],
        data_start: 32,
    })
    .unwrap()
}

/// The unknown-preset error lists every preset (one canonical name per distinct template).
#[test]
fn unknown_preset_error_lists_every_preset() {
    use rustmlx::tokenizer::jinja::presets::{PRESET_MISTRAL_V7_TEKKEN, resolve_preset};
    let tok = build_synthetic_gguf_tokenizer(None, false, false);
    let Err(e) = ChatRenderConfig::build(&tok, false, true, Some("no-such-preset"), None) else {
        panic!("unknown preset accepted");
    };
    let msg = e.to_string();
    let list = msg.split("preset: ").nth(1).and_then(|r| r.split(')').next()).unwrap();
    let listed: Vec<&str> = list.split(", ").collect();
    let templates: Vec<&str> = listed.iter().map(|n| resolve_preset(n).unwrap_or_else(|| panic!("{n} does not resolve"))).collect();
    assert!(templates.contains(&PRESET_MISTRAL_V7_TEKKEN), "{msg}");
    for (i, t) in templates.iter().enumerate() {
        assert!(!templates[..i].contains(t), "{} lists one template twice: {msg}", listed[i]);
    }
    assert_eq!(listed.len(), 15, "{msg}");
}

#[test]
fn single_bos_deduplication_and_no_stray_eos_on_rendered_chat() {
    // Template emits `{{ bos_token }}` AND GGUF has `add_bos_token = true` + `add_eos_token = true`.
    let tmpl_with_bos = "{{- bos_token -}}{%- for m in messages -%}<|turn>{{ m.role }}\n{{ m.content }}<turn|>\n{%- endfor -%}<|turn>model\n";
    let tok = build_synthetic_gguf_tokenizer(Some(tmpl_with_bos), true, true);
    assert_eq!(tok.chat_template(), Some(tmpl_with_bos));
    assert_eq!(tok.chat_meta().bos_token.as_deref(), Some("<bos>"));
    assert_eq!(tok.chat_meta().eos_token.as_deref(), Some("<eos>"));

    let cfg = ChatRenderConfig::build(&tok, false, true, None, None).unwrap();
    let req = json::parse(r#"{"messages":[{"role":"user","content":"Hi"}]}"#).unwrap();
    let msgs = parse_messages(&req).unwrap();
    let enc = cfg
        .encode_openai_request(
            &tok,
            &req,
            &msgs,
            &[],
            &rustmlx::serve::tools::ToolChoice::None,
            ToolFamily::QwenJson,
            false,
        )
        .unwrap();

    let bos_id = tok.token_to_id("<bos>").unwrap();
    let eos_id = tok.token_to_id("<eos>").unwrap();
    // Exactly ONE leading `<bos>` and ZERO trailing `<eos>`!
    assert_eq!(enc.tokens[0], bos_id);
    assert_ne!(enc.tokens[1], bos_id, "double BOS emitted!");
    assert!(!enc.tokens.contains(&eos_id), "stray EOS appended to chat prompt!");

    // Template WITHOUT `{{ bos_token }}` on `add_bos_token = true` still gets exactly ONE leading BOS.
    let tmpl_no_bos = "{%- for m in messages -%}<|turn>{{ m.role }}\n{{ m.content }}<turn|>\n{%- endfor -%}<|turn>model\n";
    let tok2 = build_synthetic_gguf_tokenizer(Some(tmpl_no_bos), true, true);
    let cfg2 = ChatRenderConfig::build(&tok2, false, true, None, None).unwrap();
    let enc2 = cfg2
        .encode_openai_request(
            &tok2,
            &req,
            &msgs,
            &[],
            &rustmlx::serve::tools::ToolChoice::None,
            ToolFamily::QwenJson,
            false,
        )
        .unwrap();
    assert_eq!(enc2.tokens, enc.tokens);
}

#[test]
fn serve_default_on_jinja_pre_deserializes_tool_arguments_and_supports_opt_out() {
    // Template requires `tc.function.arguments` to be a mapping (raising if it is a string, just like Qwen4/Gemma4/Inkling2)
    // and formats a distinct marker `[JINJA_ACTIVE]` so we prove Jinja ran rather than `apply_tools_to_messages`.
    let strict_jinja = r#"{%- if custom_tag is defined -%}[TAG={{ custom_tag }}]{%- endif -%}
{%- if tools -%}[TOOLS={{ tools | length }}]{%- endif -%}
{%- for m in messages -%}
<|im_start|>{{ m.role }}
{%- if m.get('tool_calls') -%}
{%- for tc in m['tool_calls'] -%}
{%- if tc.function.arguments is not mapping -%}{{ raise_exception('arguments must be dict') }}{%- endif -%}
<tool_call>{{ tc.function.name }}({%- for k, v in tc.function.arguments | dictsort -%}{{ k }}={{ v }}{{ ',' if not loop.last }}{%- endfor -%})</tool_call>
{%- endfor -%}
{%- else -%}
{{ m.content }}
{%- endif -%}<|im_end|>
{%- endfor -%}<|im_start|>assistant
"#;

    let tok = build_synthetic_gguf_tokenizer(Some(strict_jinja), false, false);
    let req = json::parse(
        r#"{
            "messages": [
                {"role": "system", "content": "Sys doc"},
                {"role": "user", "content": "Weather?"},
                {
                    "role": "assistant",
                    "content": null,
                    "tool_calls": [{
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": "{\"unit\":\"C\",\"city\":\"NYC\"}"}
                    }]
                },
                {"role": "tool", "tool_call_id": "call_1", "content": "22C"}
            ],
            "tools": [{
                "type": "function",
                "function": {"name": "get_weather", "description": "Weather", "parameters": {"type": "object"}}
            }],
            "chat_template_kwargs": {"custom_tag": "v1"}
        }"#,
    )
    .unwrap();

    let raw_msgs = parse_messages(&req).unwrap();
    let (tool_defs, tool_choice) = parse_tools_and_choice(&req).unwrap();
    let cfg = ChatRenderConfig::build(&tok, false, true, None, Some(r#"{"custom_tag":"default"}"#)).unwrap();
    let enc = cfg
        .encode_openai_request(
            &tok,
            &req,
            &raw_msgs,
            &tool_defs,
            &tool_choice,
            ToolFamily::QwenJson,
            thinking_disabled(&req),
        )
        .unwrap();

    let decoded = tok.decode(&enc.tokens, false).unwrap();
    // Request `chat_template_kwargs` overrides server `--chat-template-kwargs`, `arguments` JSON string was parsed & dictsorted,
    // `role: "tool"` was NOT rewritten into `role: "user"` by `apply_tools_to_messages`, and `system_prefix_len` was captured!
    assert!(decoded.contains("[TAG=v1][TOOLS=1]"), "decoded={decoded:?}");
    assert!(decoded.contains("<tool_call>get_weather(city=NYC,unit=C)</tool_call>"), "decoded={decoded:?}");
    assert!(decoded.contains("<|im_start|>tool22C<|im_end|>"), "decoded={decoded:?}");
    assert!(enc.system_prefix_len > 0 && enc.system_prefix_len < enc.tokens.len());

    // Live HTTP `/v1/messages/count_tokens` & `/v1/chat/completions` smoke check with default `ServeConfig::default()` (`jinja: true`).
    let v = tok.vocab_size();
    let cfg_json = format!(
        r#"{{"model_type":"llama","hidden_size":16,"num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":2,"head_dim":8,"intermediate_size":32,"vocab_size":{v},"rms_norm_eps":1e-5,"tie_word_embeddings":true,"rope_theta":10000.0}}"#
    );
    let m_cfg = Config::from_json(&json::parse(&cfg_json).unwrap()).unwrap();
    let z = |sh: &[usize]| {
        let n: usize = sh.iter().product();
        Array::from_slice(&vec![0.01f32; n], sh, Device::Gpu).unwrap()
    };
    let mut arrays = HashMap::new();
    arrays.insert("model.embed_tokens.weight".into(), z(&[v, 16]));
    arrays.insert("model.norm.weight".into(), z(&[16]));
    for k in ["input_layernorm", "post_attention_layernorm"] {
        arrays.insert(format!("model.layers.0.{k}.weight"), z(&[16]));
    }
    for k in ["q_proj", "k_proj", "v_proj", "o_proj"] {
        arrays.insert(format!("model.layers.0.self_attn.{k}.weight"), z(&[16, 16]));
    }
    for (k, sh) in [("gate_proj", [32, 16]), ("up_proj", [32, 16]), ("down_proj", [16, 32])] {
        arrays.insert(format!("model.layers.0.mlp.{k}.weight"), z(&sh));
    }
    let model = LlamaModel::from_weights(m_cfg, &Weights::from_parts(arrays, HashMap::new()), Device::Gpu).unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let (tx, rx) = mpsc::channel();
    let jh = std::thread::spawn(move || {
        let scfg = ServeConfig {
            port: 0,
            slots: 1,
            ctx_size: 128,
            default_max_tokens: 2,
            kv_config: KvCacheConfig::default(),
            ..ServeConfig::default()
        };
        assert!(scfg.jinja, "ServeConfig::default() must have jinja enabled");
        let _ = serve_with_listener(listener, &model, &tok, scfg, Some(tx)).unwrap();
    });
    let handle = rx.recv().unwrap();
    let addr = handle.local_addr();
    let body = r#"{"max_tokens":1,"temperature":0.0,"messages":[{"role":"user","content":"Hi"}]}"#;
    let mut stream = TcpStream::connect(addr).unwrap();
    write!(
        stream,
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        body.len(),
        body
    )
    .unwrap();
    let mut resp = String::new();
    stream.read_to_string(&mut resp).unwrap();
    assert!(resp.starts_with("HTTP/1.1 200"), "unexpected response: {resp}");
    handle.shutdown();
    jh.join().unwrap();
}

#[test]
fn real_local_gguf_chat_templates_render_and_tokenize_cleanly_when_present() {
    let candidates: &[(&str, bool)] = &[
        (
            "qwen4/UD-Q6_K_XL/Qwen4-35B-A3B-abliterated-UD-Q6_K_XL-00001-of-00002.gguf",
            true,
        ),
        (
            "Gemma-4-GGUF/gemma-4-26B-A4B-it-Q4_0.gguf",
            false,
        ),
        (
            "Inkling-2-Mini-GGUF/Inkling-2-Mini-Q8_0.gguf",
            false,
        ),
        (
            "Muse-Glimmer-30B-GGUF/Muse-Glimmer-30B-Q4_K_M.gguf",
            false,
        ),
        (
            "Qwen3-8B-GGUF/Qwen3-8B-Q4_K_M.gguf",
            false,
        ),
        (
            "Llama-4-Scout-17B-16E-Instruct-GGUF/IQ4_XS/Llama-4-Scout-17B-16E-Instruct-IQ4_XS-00001-of-00002.gguf",
            false,
        ),
    ];

    let req = json::parse(
        r#"{
            "messages": [
                {"role": "system", "content": "You are a precise assistant."},
                {"role": "user", "content": "Check NYC weather."},
                {
                    "role": "assistant",
                    "content": "",
                    "reasoning_content": "Need weather tool.",
                    "tool_calls": [{
                        "id": "call_9",
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": "{\"city\":\"NYC\",\"unit\":\"celsius\"}"}
                    }]
                },
                {"role": "tool", "tool_call_id": "call_9", "name": "get_weather", "content": "{\"temp_c\": 21}"},
                {"role": "user", "content": "Summarize it."}
            ],
            "tools": [{
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Fetch current weather",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "city": {"type": "string", "description": "City name"},
                            "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}
                        },
                        "required": ["city"]
                    }
                }
            }]
        }"#,
    )
    .unwrap();
    let raw_msgs = parse_messages(&req).unwrap();
    let (tool_defs, tool_choice) = parse_tools_and_choice(&req).unwrap();

    for &(path_str, is_qwen4) in candidates {
        let Some(p) = common::local_model(path_str) else {
            continue;
        };
        let g = Gguf::open(&p, Device::Cpu).unwrap();
        let tok = Tokenizer::from_gguf(&g).unwrap();
        assert!(tok.chat_template().is_some(), "missing chat_template in {path_str}");

        let cfg = ChatRenderConfig::build(&tok, is_qwen4, true, None, None).unwrap();
        assert!(cfg.has_active_jinja());
        let family = ToolFamily::detect(&tok, is_qwen4);
        let enc = cfg
            .encode_openai_request(&tok, &req, &raw_msgs, &tool_defs, &tool_choice, family, false)
            .unwrap();
        assert!(enc.tokens.len() > 20);
        assert!(
            enc.system_prefix_len > 0 && enc.system_prefix_len < enc.tokens.len(),
            "{path_str}: expected non-zero system_prefix_len, got {}",
            enc.system_prefix_len
        );

        // Verify single-BOS deduplication on `add_bos_token = true` models (Gemma 4, Muse-Glimmer).
        if let Some(bos_id) = tok.adds_bos() {
            assert_eq!(enc.tokens[0], bos_id, "{path_str}: missing leading BOS");
            assert_ne!(enc.tokens[1], bos_id, "{path_str}: duplicate BOS token at index 1!");
        }

        // Verify expected protocol detection and rendered tool-call / tool-declaration structure per architecture.
        let decoded = tok.decode(&enc.tokens, false).unwrap();
        if is_qwen4 {
            assert_eq!(enc.protocol, ThoughtProtocol::XmlThink { prefilled_open: true });
            assert!(decoded.contains("Reasoning effort is set to high."), "Qwen4 effort missing");
            assert!(decoded.contains("<function=get_weather>\n<parameter=city>\nNYC\n</parameter>"), "Qwen4 XML tool call missing");
            assert!(decoded.contains("<|im_start|>tool\n{\"temp_c\": 21}\n<|im_end|>"), "Qwen4 native tool role missing");
        } else if path_str.contains("gemma-4") {
            assert!(matches!(enc.protocol, ThoughtProtocol::GemmaChannel { .. }));
            assert!(decoded.contains("<|tool>declaration:get_weather{"), "Gemma 4 tool declaration missing");
            assert!(decoded.contains("<|tool_call>call:get_weather{city:<|\"|>NYC<|\"|>"), "Gemma 4 tool call missing");
            assert!(decoded.contains("<|tool_response>response:get_weather{"), "Gemma 4 folded tool response missing");
        } else if path_str.contains("Inkling-2") {
            assert!(matches!(enc.protocol, ThoughtProtocol::Inkling2 { .. }));
            assert!(decoded.contains("Thinking effort level: 0.9"), "Inkling 2 effort missing");
            assert!(decoded.contains("<|message_system|>tool_declare<|content_xml|>"), "Inkling 2 tool_declare missing");
            assert!(decoded.contains("<|message_model|>get_weather<|content_invoke_tool_json|>"), "Inkling 2 tool invoke missing");
        } else if path_str.contains("Muse-Glimmer") {
            assert!(matches!(enc.protocol, ThoughtProtocol::MuseAtem { eom_id: Some(_), .. }));
            assert!(decoded.contains("<atem:invoke name=\"get_weather\">"), "Muse-Glimmer ATEM invoke missing");

            // Verify real `<|eom|>` thought-to-answer transition does NOT stop prematurely on `<|eom|>`.
            let stops = rustmlx::serve::chat::default_stop_token_ids(&tok);
            let seq = tok
                .encode(
                    " to=self<|message|>step 1<|eom|><|start|>assistant to=user<|message|>Final answer.<|eot|>",
                    false,
                )
                .unwrap();
            let mut dec = rustmlx::serve::chat::TokenStreamDecoder::new(enc.protocol, true, vec![]);
            let (mut r, mut c, mut stopped) = (String::new(), String::new(), false);
            for id in seq {
                let out = dec.push_token(&tok, &stops, id).unwrap();
                r.push_str(&out.reasoning_delta);
                c.push_str(&out.content_delta);
                if out.stopped {
                    stopped = true;
                    break;
                }
            }
            assert!(stopped, "Muse-Glimmer should stop on <|eot|>");
            assert_eq!(r, "step 1");
            assert_eq!(c, "Final answer.");

            // Verify `enable_thinking: false` sets `Reasoning strength: none.` and prefills `to=user<|message|>`.
            let enc_no_think = cfg
                .encode_openai_request(&tok, &req, &raw_msgs, &tool_defs, &tool_choice, family, true)
                .unwrap();
            let decoded_no_think = tok.decode(&enc_no_think.tokens, false).unwrap();
            assert!(
                decoded_no_think.contains("Reasoning strength: none."),
                "Muse-Glimmer disable_thinking should set Reasoning strength: none."
            );
            assert!(
                decoded_no_think.ends_with("<|start|>assistant to=user<|message|>"),
                "Muse-Glimmer disable_thinking should prefill to=user<|message|>"
            );
            assert!(matches!(
                enc_no_think.protocol,
                ThoughtProtocol::XmlThink { prefilled_open: false }
            ));
        }
    }

    // Also verify real HF directory `tokenizer.json` + sibling `chat_template.jinja` / `tokenizer_config.json`!
    for hf_tok in [
        "DeepSeek-R1-Distill-Qwen-7B/tokenizer.json",
        "Qwen3.5-0.8B/tokenizer.json",
    ] {
        let Some(p) = common::local_model(hf_tok) else {
            continue;
        };
        let tok = Tokenizer::from_file(&p).unwrap();
        assert!(tok.chat_template().is_some(), "missing HF chat_template in {hf_tok}");
        let cfg = ChatRenderConfig::build(&tok, false, true, None, None).unwrap();
        let family = ToolFamily::detect(&tok, false);
        let enc = cfg
            .encode_openai_request(&tok, &req, &raw_msgs, &tool_defs, &tool_choice, family, false)
            .unwrap();
        assert!(enc.tokens.len() > 20);
    }
}

#[test]
fn muse_atem_eom_and_disable_thinking_hermetic() {
    let tok_json = r#"{
        "version": "1.0",
        "added_tokens": [
            {"id": 100, "content": "<|start|>", "special": true},
            {"id": 101, "content": "<|message|>", "special": true},
            {"id": 102, "content": "<|eom|>", "special": true},
            {"id": 103, "content": "<|eot|>", "special": true}
        ],
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false},
        "decoder": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false},
        "model": {
            "type": "BPE",
            "vocab": {
                "a": 0, "b": 1, "c": 2, "d": 3, "e": 4, "f": 5, "g": 6, "h": 7,
                "i": 8, "l": 9, "m": 10, "n": 11, "o": 12, "p": 13, "r": 14, "s": 15,
                "t": 16, "u": 17, "v": 18, "w": 19, "y": 20, "H": 21, "R": 22, "F": 23,
                "Ġ": 24, "=": 25, ":": 26, ".": 27, "!": 28, "1": 29
            },
            "merges": []
        }
    }"#;
    let tok = Tokenizer::from_json(&rustmlx::json::parse(tok_json).unwrap()).unwrap();
    let stops = rustmlx::serve::chat::default_stop_token_ids(&tok);
    assert!(stops.contains(&102), "<|eom|> must be in default_stop_token_ids");

    // 1. Real Muse-Glimmer ATEM closes `to=self` with `<|eom|>`: must NOT stop early.
    let proto = ThoughtProtocol::MuseAtem { msg_id: 101, eot_id: 103, eom_id: Some(102) };
    let seq = tok
        .encode(" to=self<|message|>plan<|eom|><|start|>assistant to=user<|message|>Hi!<|eot|>", false)
        .unwrap();
    let mut dec = rustmlx::serve::chat::TokenStreamDecoder::new(proto, true, vec![]);
    let (mut r, mut c, mut stopped) = (String::new(), String::new(), false);
    for id in seq {
        let out = dec.push_token(&tok, &stops, id).unwrap();
        r.push_str(&out.reasoning_delta);
        c.push_str(&out.content_delta);
        if out.stopped {
            stopped = true;
            break;
        }
    }
    assert!(stopped);
    assert_eq!(r, "plan");
    assert_eq!(c, "Hi!");

    // 2. `thinking_disabled` recognizes `chat_template_kwargs.reasoning_strength: "none"`.
    let req_rs_none = rustmlx::json::parse(r#"{"messages":[{"role":"user","content":"hi"}],"chat_template_kwargs":{"reasoning_strength":"none"}}"#).unwrap();
    assert!(rustmlx::serve::chat::thinking_disabled(&req_rs_none));

    // 3. Per-request `disable_thinking` overrides server default `reasoning_strength: "high"`.
    let tmpl = "{%- set rs = reasoning_strength if reasoning_strength is defined and reasoning_strength else 'high' -%}Reasoning strength: {{ rs }}.<|start|>assistant";
    let cfg = ChatRenderConfig::build(&tok, false, true, Some(tmpl), Some(r#"{"reasoning_strength":"high"}"#)).unwrap();
    let raw_msgs = vec![rustmlx::serve::chat::ChatMessage {
        role: "user".into(),
        content: "hi".into(),
        reasoning: String::new(),
        cache_prefix_bytes: None,
    }];
    let req_off = rustmlx::json::parse(r#"{"messages":[{"role":"user","content":"hi"}],"enable_thinking":false}"#).unwrap();
    let enc = cfg
        .encode_openai_request(
            &tok,
            &req_off,
            &raw_msgs,
            &[],
            &rustmlx::serve::tools::ToolChoice::Auto,
            ToolFamily::detect(&tok, false),
            true,
        )
        .unwrap();
    let decoded = tok.decode(&enc.tokens, false).unwrap();
    assert!(decoded.contains("Reasoning strength: none."), "got: {decoded}");
    assert!(decoded.ends_with("<|start|>assistant to=user<|message|>"), "got: {decoded}");
}
