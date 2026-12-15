//! Canonicalization of OpenAI, Anthropic, and Ollama chat messages and tool definitions into
//! Jinja2 [`Value`] structures (including pre-deserializing `tool_calls[].function.arguments`).

use super::ChatMessage;
use crate::Result;
use crate::json::{self, Json};
use crate::serve::tools::ToolDef;
use crate::tokenizer::jinja::Value;

pub(super) fn synth_json_messages(msgs: &[ChatMessage]) -> Vec<Json> {
    msgs.iter()
        .map(|m| {
            let mut fields = vec![
                ("role".into(), Json::String(m.role.clone())),
                ("content".into(), Json::String(m.content.clone())),
            ];
            if !m.reasoning.is_empty() {
                fields.push(("reasoning_content".into(), Json::String(m.reasoning.clone())));
            }
            Json::Object(fields)
        })
        .collect()
}

pub(super) fn tools_to_jinja_value(raw_tools: Option<&Json>, defs: &[ToolDef]) -> Value {
    if let Some(Json::Array(arr)) = raw_tools
        && !arr.is_empty()
    {
        let mut out = Vec::with_capacity(arr.len());
        for item in arr {
            if item.get("function").is_some() {
                let mut v = Value::from_json(item);
                if let Value::Map(ref mut entries) = v
                    && !entries.iter().any(|(k, _)| k == "type")
                {
                    entries.insert(0, ("type".into(), Value::Str("function".into())));
                }
                out.push(v);
            } else {
                out.push(Value::Map(vec![
                    ("type".into(), Value::Str("function".into())),
                    ("function".into(), Value::from_json(item)),
                ]));
            }
        }
        return Value::List(out);
    }
    Value::List(
        defs.iter()
            .map(|t| {
                Value::Map(vec![
                    ("type".into(), Value::Str("function".into())),
                    (
                        "function".into(),
                        Value::Map(vec![
                            ("name".into(), Value::Str(t.name.clone())),
                            ("description".into(), Value::Str(t.description.clone())),
                            ("parameters".into(), Value::from_json(&t.parameters)),
                        ]),
                    ),
                ])
            })
            .collect(),
    )
}

/// Normalize raw OpenAI message objects for Jinja2 templates:
/// - `"role": "developer"` -> `"system"`
/// - missing or `null` `"content"` -> `""`
/// - when `parse_tool_arg_strings == true`, parses `tool_calls[].function.arguments` JSON object
///   strings into `Value::Map` so Qwen4, Gemma 4, Inkling 2, Llama 4, and Muse-Glimmer can iterate
///   over `arguments`.
pub(super) fn canonicalize_messages(
    raw_msgs: &[Json],
    parse_tool_arg_strings: bool,
) -> (Vec<Value>, bool) {
    let mut out = Vec::with_capacity(raw_msgs.len());
    let mut parsed_any_arg_str = false;

    for item in raw_msgs {
        let Json::Object(entries) = item else {
            out.push(Value::from_json(item));
            continue;
        };
        let mut map_entries = Vec::with_capacity(entries.len() + 1);
        let mut saw_content = false;
        for (k, v) in entries {
            match k.as_str() {
                "role" => {
                    let r = match v.as_str() {
                        Some("developer") => "system",
                        Some(s) => s,
                        None => "",
                    };
                    map_entries.push(("role".into(), Value::Str(r.to_string())));
                }
                "content" => {
                    saw_content = true;
                    let cv = match v {
                        Json::Null => Value::Str(String::new()),
                        other => Value::from_json(other),
                    };
                    map_entries.push(("content".into(), cv));
                }
                "tool_calls" => {
                    if let Json::Array(tcs) = v {
                        let mut tc_vals = Vec::with_capacity(tcs.len());
                        for tc in tcs {
                            let (tcv, did_parse) =
                                canonicalize_tool_call(tc, parse_tool_arg_strings);
                            parsed_any_arg_str |= did_parse;
                            tc_vals.push(tcv);
                        }
                        map_entries.push(("tool_calls".into(), Value::List(tc_vals)));
                    } else {
                        map_entries.push(("tool_calls".into(), Value::from_json(v)));
                    }
                }
                _ => {
                    map_entries.push((k.clone(), Value::from_json(v)));
                }
            }
        }
        if !saw_content {
            map_entries.push(("content".into(), Value::Str(String::new())));
        }
        out.push(Value::Map(map_entries));
    }

    (out, parsed_any_arg_str)
}

fn canonicalize_tool_call(tc: &Json, parse_arg_str: bool) -> (Value, bool) {
    let Json::Object(entries) = tc else {
        return (Value::from_json(tc), false);
    };
    let mut did_parse = false;
    let mut out = Vec::with_capacity(entries.len());
    for (k, v) in entries {
        if k == "function"
            && let Json::Object(fn_entries) = v
        {
            let mut fn_out = Vec::with_capacity(fn_entries.len());
            for (fk, fv) in fn_entries {
                if fk == "arguments"
                    && parse_arg_str
                    && let Json::String(s) = fv
                {
                    let trimmed = s.trim();
                    if trimmed.is_empty() {
                        did_parse = true;
                        fn_out.push(("arguments".into(), Value::Map(Vec::new())));
                        continue;
                    } else if let Ok(parsed @ Json::Object(_)) = json::parse(trimmed) {
                        did_parse = true;
                        fn_out.push(("arguments".into(), Value::from_json(&parsed)));
                        continue;
                    }
                }
                fn_out.push((fk.clone(), Value::from_json(fv)));
            }
            out.push(("function".into(), Value::Map(fn_out)));
        } else if k == "arguments"
            && parse_arg_str
            && let Json::String(s) = v
            && let Ok(parsed @ Json::Object(_)) = json::parse(s.trim())
        {
            did_parse = true;
            out.push(("arguments".into(), Value::from_json(&parsed)));
        } else {
            out.push((k.clone(), Value::from_json(v)));
        }
    }
    (Value::Map(out), did_parse)
}

/// Convert an Anthropic `/v1/messages` request JSON into canonical OpenAI `messages` (`Vec<Json>`)
/// and flat [`ChatMessage`]s for Jinja2 rendering + `cache_control` boundary tracking.
pub(super) fn anthropic_to_openai_messages(root: &Json) -> Result<(Vec<Json>, Vec<ChatMessage>)> {
    let mut json_out = Vec::new();
    let mut flat_out = Vec::new();

    if let Some(sys) = root.get("system").filter(|v| !v.is_null()) {
        let (sys_txt, cache_at) = match sys {
            Json::String(s) => (s.clone(), None),
            Json::Array(parts) => {
                let mut acc = String::new();
                let mut cc = None;
                for p in parts {
                    if let Some(t) = p.get("text").and_then(Json::as_str) {
                        acc.push_str(t);
                    }
                    if p.get("cache_control").is_some_and(|v| !v.is_null()) {
                        cc = Some(acc.len());
                    }
                }
                (acc, cc)
            }
            _ => (String::new(), None),
        };
        if !sys_txt.is_empty() {
            json_out.push(Json::Object(vec![
                ("role".into(), Json::String("system".into())),
                ("content".into(), Json::String(sys_txt.clone())),
            ]));
            flat_out.push(ChatMessage {
                role: "system".into(),
                content: sys_txt,
                reasoning: String::new(),
                cache_prefix_bytes: cache_at,
            });
        }
    }

    if let Some(arr) = root.get("messages").and_then(Json::as_array) {
        for m in arr {
            let role = m.get("role").and_then(Json::as_str).unwrap_or("user");
            match m.get("content") {
                Some(Json::String(s)) => {
                    let cc = m
                        .get("cache_control")
                        .filter(|v| !v.is_null())
                        .map(|_| s.len());
                    json_out.push(Json::Object(vec![
                        ("role".into(), Json::String(role.to_string())),
                        ("content".into(), Json::String(s.clone())),
                    ]));
                    flat_out.push(ChatMessage {
                        role: role.to_string(),
                        content: s.clone(),
                        reasoning: String::new(),
                        cache_prefix_bytes: cc,
                    });
                }
                Some(Json::Array(blocks)) => {
                    let mut text = String::new();
                    let mut reasoning = String::new();
                    let mut tool_calls = Vec::new();
                    let mut tool_results = Vec::new();
                    let mut cc = None;
                    for b in blocks {
                        let bty = b.get("type").and_then(Json::as_str).unwrap_or("text");
                        match bty {
                            "text" => {
                                if let Some(t) = b.get("text").and_then(Json::as_str) {
                                    text.push_str(t);
                                }
                                if b.get("cache_control").is_some_and(|v| !v.is_null()) {
                                    cc = Some(text.len());
                                }
                            }
                            "thinking" => {
                                if let Some(t) = b.get("thinking").and_then(Json::as_str) {
                                    reasoning.push_str(t);
                                }
                            }
                            "tool_use" => {
                                let id = b.get("id").and_then(Json::as_str).unwrap_or("").to_string();
                                let name = b
                                    .get("name")
                                    .and_then(Json::as_str)
                                    .unwrap_or("tool")
                                    .to_string();
                                let input = b
                                    .get("input")
                                    .cloned()
                                    .unwrap_or_else(|| Json::Object(Vec::new()));
                                tool_calls.push(Json::Object(vec![
                                    ("id".into(), Json::String(id)),
                                    ("type".into(), Json::String("function".into())),
                                    (
                                        "function".into(),
                                        Json::Object(vec![
                                            ("name".into(), Json::String(name)),
                                            ("arguments".into(), input),
                                        ]),
                                    ),
                                ]));
                            }
                            "tool_result" => {
                                let tcid = b
                                    .get("tool_use_id")
                                    .and_then(Json::as_str)
                                    .unwrap_or("")
                                    .to_string();
                                let content_str = match b.get("content") {
                                    Some(Json::String(s)) => s.clone(),
                                    Some(Json::Array(sub)) => sub
                                        .iter()
                                        .filter_map(|sp| sp.get("text").and_then(Json::as_str))
                                        .collect::<String>(),
                                    Some(other) => other.to_json(),
                                    None => String::new(),
                                };
                                tool_results.push((tcid, content_str));
                            }
                            _ => {}
                        }
                    }

                    for (tcid, tr_txt) in tool_results {
                        json_out.push(Json::Object(vec![
                            ("role".into(), Json::String("tool".into())),
                            ("tool_call_id".into(), Json::String(tcid)),
                            ("content".into(), Json::String(tr_txt.clone())),
                        ]));
                        flat_out.push(ChatMessage {
                            role: "tool".into(),
                            content: tr_txt,
                            reasoning: String::new(),
                            cache_prefix_bytes: None,
                        });
                    }

                    if !text.is_empty()
                        || !reasoning.is_empty()
                        || !tool_calls.is_empty()
                        || json_out.is_empty()
                    {
                        let mut fields = vec![
                            ("role".into(), Json::String(role.to_string())),
                            ("content".into(), Json::String(text.clone())),
                        ];
                        if !reasoning.is_empty() {
                            fields.push(("reasoning_content".into(), Json::String(reasoning.clone())));
                        }
                        if !tool_calls.is_empty() {
                            fields.push(("tool_calls".into(), Json::Array(tool_calls)));
                        }
                        json_out.push(Json::Object(fields));
                        flat_out.push(ChatMessage {
                            role: role.to_string(),
                            content: text,
                            reasoning,
                            cache_prefix_bytes: cc,
                        });
                    }
                }
                _ => {}
            }
        }
    }

    Ok((json_out, flat_out))
}
