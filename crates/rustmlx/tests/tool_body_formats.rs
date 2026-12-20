//! Each `<tool_call>` format parses only its own body: a JSON call inside a Qwen XML or GLM
//! region, and an XML call inside a Qwen JSON region, stay content (the reference parser fails
//! them; `fixtures/tool_parity.json` holds the grammar side of the same cases).
#![allow(clippy::unwrap_used, clippy::expect_used)]

use rustmlx::json;
use rustmlx::serve::tools::{ToolDef, ToolFamily, ToolStreamParser};

const JSON_CALL: &str =
    "<tool_call>\n{\"name\": \"get_time\", \"arguments\": {\"tz\": \"UTC\"}}\n</tool_call>";
const XML_CALL: &str = "<tool_call>\n<function=get_time>\n<parameter=tz>\nUTC\n</parameter>\n</function>\n</tool_call>";
const GLM_CALL: &str =
    "<tool_call>get_time<arg_key>tz</arg_key><arg_value>UTC</arg_value></tool_call>";

fn parse(family: ToolFamily, text: &str) -> (String, usize) {
    let params =
        json::parse(r#"{"type":"object","properties":{"tz":{"type":"string"}},"required":["tz"]}"#)
            .unwrap();
    let tools = vec![ToolDef {
        name: "get_time".into(),
        description: "Time".into(),
        parameters: params,
        strict: false,
    }];
    let mut p = ToolStreamParser::new(true, family, tools, 1);
    let (mut content, _) = p.push(text);
    content.push_str(&p.finish().0);
    (content, p.completed_calls().len())
}

#[test]
fn a_call_region_takes_only_its_formats_body() {
    for (family, own, others) in [
        (ToolFamily::Qwen4Xml, XML_CALL, [JSON_CALL, GLM_CALL]),
        (ToolFamily::Glm, GLM_CALL, [JSON_CALL, XML_CALL]),
        (ToolFamily::QwenJson, JSON_CALL, [XML_CALL, GLM_CALL]),
    ] {
        assert_eq!(
            parse(family, own),
            (String::new(), 1),
            "{family:?} own body"
        );
        for other in others {
            assert_eq!(
                parse(family, other),
                (other.to_string(), 0),
                "{family:?} foreign body {other}"
            );
        }
    }
    // The fallback for templates that name no format takes either.
    assert_eq!(parse(ToolFamily::Generic, JSON_CALL).1, 1);
    assert_eq!(parse(ToolFamily::Generic, XML_CALL).1, 1);
}

#[test]
fn a_template_that_glues_xml_calls_reads_them() {
    use rustmlx::gguf::{ArrayValue, Header, Value};
    let template = "{{ '<tool_call><function=' ~ tool_call.name ~ '>' }}<parameter=tz>{{ v }}</parameter>";
    let mut tokens: Vec<String> = (0..256u32).map(|b| char::from_u32(0x100 + b).unwrap().to_string()).collect();
    tokens.push("<|im_start|>".into());
    let metadata = vec![
        ("tokenizer.ggml.model".into(), Value::String("gpt2".into())),
        ("tokenizer.ggml.pre".into(), Value::String("qwen2".into())),
        ("tokenizer.ggml.tokens".into(), Value::Array(ArrayValue::String(tokens))),
        ("tokenizer.ggml.token_type".into(), Value::Array(ArrayValue::I32([vec![1; 256], vec![3]].concat()))),
        ("tokenizer.ggml.merges".into(), Value::Array(ArrayValue::String(vec![]))),
        ("tokenizer.chat_template".into(), Value::String(template.into())),
    ];
    let tok = rustmlx::tokenizer::Tokenizer::from_gguf_header(&Header { version: 3, alignment: 32, metadata, tensors: vec![], data_start: 32 }).unwrap();
    let family = ToolFamily::detect(&tok, false);
    assert_eq!(family, ToolFamily::Generic);
    let glued = "<tool_call><function=get_time><parameter=tz>UTC</parameter></function></tool_call>";
    assert_eq!(parse(family, glued), (String::new(), 1));
}
