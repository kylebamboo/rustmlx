use super::*;

/// Images are collected in rendering order: a tool result's image (its tool message comes
/// first) before the message's own image.
#[test]
fn images_in_tool_results_come_first_in_rendering_order() {
    let root = crate::json::parse(
        r#"{"messages":[{"role":"user","content":[
            {"type":"image","source":{"type":"base64","media_type":"image/png","data":"aG8="}},
            {"type":"tool_result","tool_use_id":"t","content":[{"type":"image","source":{"type":"base64","data":"aGk="}}]},
            {"type":"text","text":"q"}]}]}"#,
    )
    .unwrap_or(Json::Null);
    let mut m = crate::serve::chat::MediaParts { marker: "<M>".into(), files: Vec::new() };
    let (msgs, _, _, _) = parse_anthropic_messages(&root, ToolFamily::QwenJson, Some(&mut m)).unwrap_or_default();
    assert_eq!(m.files, vec![b"hi".to_vec(), b"ho".to_vec()]);
    assert_eq!(msgs.iter().map(|c| c.content.as_str()).collect::<Vec<_>>(), vec!["<M>", "<M>q"]);
    let e = parse_anthropic_messages(&root, ToolFamily::QwenJson, None).err().map(|e| e.2).unwrap_or_default();
    assert!(e.contains("image input is not supported"), "{e}");
}

/// Kimi call ids number every call of the conversation, and a tool result names the call it answers
/// (not `functions.tool:0`) when the history has three `tool_use` blocks.
#[test]
fn kimi_history_ids_run_over_the_conversation() {
    let root = crate::json::parse(
        r#"{"messages":[{"role":"user","content":"go"},
            {"role":"assistant","content":[{"type":"tool_use","id":"a","name":"get_time","input":{}},{"type":"tool_use","id":"b","name":"get_time","input":{"tz":"CET"}}]},
            {"role":"user","content":[{"type":"tool_result","tool_use_id":"a","content":"one"},{"type":"tool_result","tool_use_id":"b","content":"two"}]},
            {"role":"assistant","content":[{"type":"tool_use","id":"c","name":"get_weather","input":{}}]},
            {"role":"user","content":[{"type":"tool_result","tool_use_id":"c","content":"three"}]}]}"#,
    )
    .unwrap_or(Json::Null);
    let (msgs, extras, _, _) = parse_anthropic_messages(&root, ToolFamily::Kimi, None).unwrap_or_default();
    let out = super::super::tools::apply_tools_to_messages(&msgs, Some(&Json::Array(extras)), &[], &ToolChoice::Auto, ToolFamily::Kimi);
    let all: String = out.iter().map(|m| m.content.as_str()).collect::<Vec<_>>().join("|");
    for want in ["functions.get_time:0<", "functions.get_time:1<", "functions.get_weather:2<", "## Return of functions.get_time:0\none", "## Return of functions.get_time:1\ntwo", "## Return of functions.get_weather:2\nthree"] {
        assert!(all.contains(want), "{want} missing in {all}");
    }
}

/// The history's call count is the numbering the prompt got: every `tool_use` block counts, whatever the
/// message's role (the base of the ids of the new turn's Kimi calls), and a call-free history counts 0.
#[test]
fn history_calls_are_the_calls_the_prompt_numbers() {
    let root = crate::json::parse(
        r#"{"messages":[{"role":"user","content":[{"type":"text","text":"go"},{"type":"tool_use","id":"u","name":"f","input":{}}]},
            {"role":"assistant","content":[{"type":"tool_use","id":"a","name":"f","input":{}},{"type":"tool_use","id":"b","name":"f","input":{}}]},
            {"role":"user","content":[{"type":"tool_result","tool_use_id":"b","content":"x"}]}]}"#,
    )
    .unwrap_or(Json::Null);
    let (msgs, _, _, calls) = parse_anthropic_messages(&root, ToolFamily::Kimi, None).unwrap_or_default();
    assert_eq!(calls, 3);
    assert_eq!(crate::serve::chat::history_call_count(&root), calls, "the two counts agree");
    assert!(msgs[1].content.contains("functions.f:2"), "{}", msgs[1].content);
    let none = crate::json::parse(r#"{"messages":[{"role":"user","content":"hi"}]}"#).unwrap_or(Json::Null);
    assert_eq!(parse_anthropic_messages(&none, ToolFamily::Kimi, None).map(|p| p.3).unwrap_or(9), 0);
}

/// An Anthropic request with tool history but no declared `tools` renders its tool results through the family
/// wrapper (the calls are rendered in the family's syntax whether or not tools are declared, so a result left raw
/// would not match them), and the history renders exactly as it does when the tools are declared: a conversation's
/// prompt prefix does not change when a later request drops or adds `tools` (prefix cache reuse).
#[test]
fn tool_history_without_declared_tools_renders_through_the_family() {
    use crate::serve::tools::{apply_tools_to_messages, format::render_result};
    let root = crate::json::parse(
        r#"{"messages":[{"role":"user","content":"go"},
            {"role":"assistant","content":[{"type":"text","text":"ok"},{"type":"tool_use","id":"a","name":"get_time","input":{"tz":"CET"}}]},
            {"role":"user","content":[{"type":"tool_result","tool_use_id":"a","content":"noon"}]}]}"#,
    )
    .unwrap_or(Json::Null);
    let def = ToolDef { name: "get_time".into(), description: String::new(), parameters: Json::Null, strict: false };
    let families = [ToolFamily::QwenJson, ToolFamily::Qwen4Xml, ToolFamily::Kimi, ToolFamily::Harmony, ToolFamily::Mistral { args_tag: true }, ToolFamily::Generic];
    for family in families {
        let (msgs, extras, _, calls) = parse_anthropic_messages(&root, family, None).unwrap_or_default();
        assert_eq!(calls, 1);
        let extras = Json::Array(extras);
        let bare = apply_tools_to_messages(&msgs, Some(&extras), &[], &ToolChoice::Auto, family);
        let call_id = (family == ToolFamily::Kimi).then_some("functions.get_time:0");
        let (role, content) = render_result(family, "get_time", call_id, "noon");
        let result = bare.iter().find(|m| m.content == content).unwrap_or_else(|| panic!("{family:?}: the result is not wrapped: {bare:?}"));
        assert_eq!(result.role, role, "{family:?}");
        // declaring the tool only adds its declaration block: the history messages are the same
        let declared = apply_tools_to_messages(&msgs, Some(&extras), std::slice::from_ref(&def), &ToolChoice::Auto, family);
        let history = |v: &[ChatMessage]| v.iter().filter(|m| m.role != "system").map(|m| (m.role.clone(), m.content.clone())).collect::<Vec<_>>();
        assert_eq!(history(&bare), history(&declared), "{family:?}");
    }
}

/// A message's `tool_use` blocks render as one call section (Kimi's `<|tool_calls_section_begin|>`, DeepSeek's
/// calls block, Mistral v3's JSON array) exactly as the OpenAI path renders the same message's `tool_calls`, and
/// the ids of Kimi's calls keep counting across messages.
#[test]
fn a_messages_tool_use_blocks_render_as_one_section_like_openai_tool_calls() {
    use crate::serve::tools::apply_tools_to_messages;
    let anth = crate::json::parse(
        r#"{"messages":[{"role":"user","content":"go"},
            {"role":"assistant","content":[{"type":"text","text":"ok"},{"type":"tool_use","id":"a","name":"get_time","input":{}},{"type":"tool_use","id":"b","name":"get_time","input":{"tz":"CET"}}]},
            {"role":"user","content":[{"type":"tool_result","tool_use_id":"a","content":"1"},{"type":"tool_result","tool_use_id":"b","content":"2"}]},
            {"role":"assistant","content":[{"type":"tool_use","id":"c","name":"get_weather","input":{}}]}]}"#,
    )
    .unwrap_or(Json::Null);
    let openai = crate::json::parse(
        r#"[{"role":"user","content":"go"},
            {"role":"assistant","content":"ok","tool_calls":[{"id":"a","function":{"name":"get_time","arguments":"{}"}},{"id":"b","function":{"name":"get_time","arguments":"{\"tz\":\"CET\"}"}}]},
            {"role":"tool","tool_call_id":"a","content":"1"},{"role":"tool","tool_call_id":"b","content":"2"},
            {"role":"assistant","content":"","tool_calls":[{"id":"c","function":{"name":"get_weather","arguments":"{}"}}]}]"#,
    )
    .unwrap_or(Json::Null);
    let flat: Vec<ChatMessage> = openai
        .as_array()
        .unwrap_or(&[])
        .iter()
        .map(|m| ChatMessage {
            role: m.get("role").and_then(Json::as_str).unwrap_or("").into(),
            content: m.get("content").and_then(Json::as_str).unwrap_or("").into(),
            reasoning: String::new(),
            cache_prefix_bytes: None,
        })
        .collect();
    for family in [ToolFamily::Kimi, ToolFamily::DeepSeek, ToolFamily::Mistral { args_tag: false }, ToolFamily::Mistral { args_tag: true }, ToolFamily::QwenJson, ToolFamily::Harmony] {
        let (msgs, extras, _, calls) = parse_anthropic_messages(&anth, family, None).unwrap_or_default();
        assert_eq!(calls, 3, "{family:?}");
        let a = apply_tools_to_messages(&msgs, Some(&Json::Array(extras)), &[], &ToolChoice::Auto, family);
        let o = apply_tools_to_messages(&flat, Some(&openai), &[], &ToolChoice::Auto, family);
        let view = |v: &[ChatMessage]| v.iter().map(|m| (m.role.clone(), m.content.clone())).collect::<Vec<_>>();
        assert_eq!(view(&a), view(&o), "{family:?}");
    }
    let (msgs, _, _, _) = parse_anthropic_messages(&anth, ToolFamily::Kimi, None).unwrap_or_default();
    assert_eq!(msgs[1].content.matches("<|tool_calls_section_begin|>").count(), 1, "{}", msgs[1].content);
    assert!(msgs[1].content.contains("functions.get_time:1<"), "{}", msgs[1].content);
}

/// Block order survives: the call section sits where the first `tool_use` was, later text follows it, and a cache
/// breakpoint on that text moves with it. A `tool_use` without an `id` pairs with the next result that names no known
/// call, by position; with duplicate ids the first call wins.
#[test]
fn tool_use_keeps_block_order_and_id_less_calls_pair_by_position() {
    let root = crate::json::parse(
        r#"{"messages":[{"role":"user","content":"go"},
            {"role":"assistant","content":[{"type":"text","text":"before"},{"type":"tool_use","id":"a","name":"f","input":{}},{"type":"text","text":"after","cache_control":{"type":"ephemeral"}},{"type":"tool_use","id":"b","name":"g","input":{}}]}]}"#,
    )
    .unwrap_or(Json::Null);
    let (msgs, _, _, calls) = parse_anthropic_messages(&root, ToolFamily::Kimi, None).unwrap_or_default();
    assert_eq!(calls, 2);
    let c = &msgs[1].content;
    let (sec, after, end) = (c.find("<|tool_calls_section_begin|>"), c.find("after"), c.find("<|tool_calls_section_end|>"));
    assert!(c.starts_with("before\n") && sec < end && end < after && c.matches("<|tool_calls_section_begin|>").count() == 1, "{c}");
    assert!(c.contains("functions.f:0") && c.contains("functions.g:1") && c.ends_with("after"), "{c}");
    assert_eq!(msgs[1].cache_prefix_bytes, Some(c.len()), "the breakpoint follows the text it was on");
    // no ids: results pair by position; duplicate ids: the first call wins
    let root = crate::json::parse(
        r#"{"messages":[{"role":"user","content":"go"},
            {"role":"assistant","content":[{"type":"tool_use","name":"f","input":{}},{"type":"tool_use","name":"g","input":{}}]},
            {"role":"user","content":[{"type":"tool_result","content":"one"},{"type":"tool_result","content":"two"}]},
            {"role":"assistant","content":[{"type":"tool_use","id":"d","name":"h","input":{}},{"type":"tool_use","id":"d","name":"i","input":{}}]},
            {"role":"user","content":[{"type":"tool_result","tool_use_id":"d","content":"three"}]}]}"#,
    )
    .unwrap_or(Json::Null);
    let (msgs, extras, _, _) = parse_anthropic_messages(&root, ToolFamily::Kimi, None).unwrap_or_default();
    let out = crate::serve::tools::apply_tools_to_messages(&msgs, Some(&Json::Array(extras)), &[], &ToolChoice::Auto, ToolFamily::Kimi);
    let all: String = out.iter().map(|m| m.content.as_str()).collect::<Vec<_>>().join("|");
    for want in ["## Return of functions.f:0\none", "## Return of functions.g:1\ntwo", "## Return of functions.h:2\nthree"] {
        assert!(all.contains(want), "{want} missing in {all}");
    }
}
