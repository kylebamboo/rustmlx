//! Native 3-family Tool Calling for `rustmlx serve`:
//! 1. **Qwen2.5 / Qwen3 / Qwen3.5 (`ToolFamily::QwenJson`):** JSON `<tool_call>\n{"name":...,"arguments":{...}}\n</tool_call>` + `<tool_response>` user turns.
//! 2. **Qwen4 (`ToolFamily::Qwen4Xml`):** XML `<tool_call>\n<function=fn>\n<parameter=k>\nv\n</parameter>\n</function>\n</tool_call>` with schema-guided JSON type coercion.
//! 3. **Llama 3 / Llama 4 (`ToolFamily::LlamaPythonTag`):** `<|python_tag|>{"name":...,"parameters":{...}}` or JSON `{"name":...,"parameters":{...}}` + `ipython` / tool result turns.
//!
//! Includes `tools` / `tool_choice` parsing, strict tool-call grammar compilation, prompt
//! injection, and incremental streaming `ToolStreamParser` emitting OpenAI `tool_calls` deltas.

use super::chat::{ChatMessage, json_quote};
use crate::grammar::{
    Grammar, GrammarActivation, compile_gbnf, compile_json_schema,
};
use crate::json::{self, Json};
use crate::tokenizer::Tokenizer;
use crate::{Error, Result};

/// Supported native tool-calling model families (Wave 1.3).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ToolFamily {
    /// Qwen2.5 / Qwen3 / Qwen3.5 ChatML `<tool_call>{"name":...,"arguments":{...}}</tool_call>`.
    QwenJson,
    /// Qwen4 ChatML `<tool_call><function=fn><parameter=k>v</parameter></function></tool_call>`.
    Qwen4Xml,
    /// Llama 3 / Llama 4 `<|python_tag|>{"name":...,"parameters":{...}}`.
    LlamaPythonTag,
}

impl ToolFamily {
    pub fn detect(tok: &Tokenizer, is_qwen4: bool) -> Self {
        if is_qwen4 {
            Self::Qwen4Xml
        } else if tok.token_to_id("<|python_tag|>").is_some()
            || tok.token_to_id("<|start_header_id|>").is_some()
            || tok.token_to_id("<|header_start|>").is_some()
        {
            Self::LlamaPythonTag
        } else {
            Self::QwenJson
        }
    }
}

/// One declared function tool.
#[derive(Clone, Debug)]
pub struct ToolDef {
    pub name: String,
    pub description: String,
    pub parameters: Json,
    pub strict: bool,
}

/// Requested `tool_choice` mode.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum ToolChoice {
    #[default]
    Auto,
    None,
    Required,
    Named(String),
}

/// One parsed or history tool call on an assistant message.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParsedToolCall {
    pub id: String,
    pub name: String,
    /// Valid serialized JSON object string for `function.arguments`.
    pub arguments_json: String,
}

/// Incremental streaming delta for one tool call (`choices[0].delta.tool_calls[index]`).
#[derive(Clone, Debug)]
pub struct ToolCallDelta {
    pub index: usize,
    /// Present on the first delta for `index`.
    pub id: Option<String>,
    /// Present on the first delta for `index`.
    pub name: Option<String>,
    pub arguments_delta: String,
}

/// Parse OpenAI `tools` and `tool_choice` fields from a chat request JSON object.
pub fn parse_tools_and_choice(root: &Json) -> Result<(Vec<ToolDef>, ToolChoice)> {
    let mut tools = Vec::new();
    if let Some(t_val) = root.get("tools").filter(|v| !v.is_null()) {
        let arr = t_val
            .as_array()
            .ok_or_else(|| Error::InvalidArgument("\"tools\" must be an array".into()))?;
        for (i, item) in arr.iter().enumerate() {
            let ty = item.get("type").and_then(Json::as_str).unwrap_or("function");
            if ty != "function" {
                return Err(Error::Unsupported(format!(
                    "tools[{i}] type {ty:?} is not supported (expected \"function\")"
                )));
            }
            let fn_obj = item.get("function").unwrap_or(item);
            let Some(name) = fn_obj.get("name").and_then(Json::as_str) else {
                return Err(Error::InvalidArgument(format!(
                    "tools[{i}] missing string \"function.name\""
                )));
            };
            if name.is_empty()
                || !name
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
            {
                return Err(Error::InvalidArgument(format!(
                    "tools[{i}] invalid function name {name:?}"
                )));
            }
            let description = fn_obj
                .get("description")
                .and_then(Json::as_str)
                .unwrap_or("")
                .to_string();
            let parameters = fn_obj
                .get("parameters")
                .or_else(|| fn_obj.get("input_schema"))
                .cloned()
                .unwrap_or_else(|| Json::Object(vec![("type".into(), Json::String("object".into()))]));
            let strict = fn_obj
                .get("strict")
                .and_then(Json::as_bool)
                .unwrap_or(false);
            if strict {
                // Validate upfront that the tool's parameters schema compiles cleanly under fail-closed rules!
                let _ = compile_json_schema(&parameters)?;
            }
            tools.push(ToolDef {
                name: name.to_string(),
                description,
                parameters,
                strict,
            });
        }
    }

    let choice = match root.get("tool_choice").filter(|v| !v.is_null()) {
        None => ToolChoice::Auto,
        Some(Json::String(s)) => match s.as_str() {
            "auto" => ToolChoice::Auto,
            "none" => ToolChoice::None,
            "required" | "any" => ToolChoice::Required,
            other => {
                return Err(Error::InvalidArgument(format!(
                    "unsupported \"tool_choice\" {other:?}"
                )));
            }
        },
        Some(obj @ Json::Object(_)) => {
            let ty = obj.get("type").and_then(Json::as_str).unwrap_or("function");
            match ty {
                "auto" => ToolChoice::Auto,
                "none" => ToolChoice::None,
                "any" | "required" => ToolChoice::Required,
                "function" | "tool" => {
                    let name = obj
                        .get("function")
                        .and_then(|f| f.get("name"))
                        .or_else(|| obj.get("name"))
                        .and_then(Json::as_str)
                        .ok_or_else(|| {
                            Error::InvalidArgument(
                                "tool_choice object missing function \"name\"".into(),
                            )
                        })?;
                    ToolChoice::Named(name.to_string())
                }
                other => {
                    return Err(Error::InvalidArgument(format!(
                        "unsupported tool_choice.type {other:?}"
                    )));
                }
            }
        }
        _ => {
            return Err(Error::InvalidArgument(
                "\"tool_choice\" must be a string or object".into(),
            ));
        }
    };

    if matches!(choice, ToolChoice::Required | ToolChoice::Named(_)) && tools.is_empty() {
        return Err(Error::InvalidArgument(
            "\"tool_choice\" requires at least one entry in \"tools\"".into(),
        ));
    }
    if let ToolChoice::Named(ref want) = choice
        && !tools.iter().any(|t| &t.name == want)
    {
        return Err(Error::InvalidArgument(format!(
            "tool_choice function {want:?} is not declared in \"tools\""
        )));
    }
    Ok((tools, choice))
}

/// Serialize a [`Json`] value back to compact RFC 8259 text.
pub fn serialize_json(v: &Json) -> String {
    match v {
        Json::Null => "null".into(),
        Json::Bool(b) => if *b { "true" } else { "false" }.into(),
        Json::Number(n) => n.as_str().to_string(),
        Json::String(s) => json_quote(s),
        Json::Array(items) => {
            let parts: Vec<String> = items.iter().map(serialize_json).collect();
            format!("[{}]", parts.join(","))
        }
        Json::Object(entries) => {
            let parts: Vec<String> = entries
                .iter()
                .map(|(k, val)| format!("{}:{}", json_quote(k), serialize_json(val)))
                .collect();
            format!("{{{}}}", parts.join(","))
        }
    }
}

/// Build the family-specific tool-declaration block and rewrite `assistant` (`tool_calls`) /
/// `tool` (`tool_call_id`) history messages into native prompt turns.
pub fn apply_tools_to_messages(
    messages: &[ChatMessage],
    raw_messages_json: Option<&Json>,
    tools: &[ToolDef],
    choice: &ToolChoice,
    family: ToolFamily,
) -> Vec<ChatMessage> {
    if tools.is_empty() && raw_messages_json.is_none() {
        return messages.to_vec();
    }
    let mut out: Vec<ChatMessage> = Vec::with_capacity(messages.len() + 1);
    let raw_arr = raw_messages_json.and_then(Json::as_array);

    for (idx, m) in messages.iter().enumerate() {
        let raw_item = raw_arr.and_then(|a| a.get(idx));
        if m.role == "assistant"
            && let Some(tc_arr) = raw_item.and_then(|it| it.get("tool_calls")).and_then(Json::as_array)
            && !tc_arr.is_empty()
        {
            let mut rendered = m.content.clone();
            for tc in tc_arr {
                let fn_obj = tc.get("function").unwrap_or(tc);
                let name = fn_obj.get("name").and_then(Json::as_str).unwrap_or("tool");
                let args_str = match fn_obj.get("arguments") {
                    Some(Json::String(s)) => s.clone(),
                    Some(other) => serialize_json(other),
                    None => "{}".into(),
                };
                if !rendered.is_empty() && !rendered.ends_with('\n') {
                    rendered.push('\n');
                }
                match family {
                    ToolFamily::QwenJson => {
                        rendered.push_str(&format!(
                            "<tool_call>\n{{\"name\": {}, \"arguments\": {}}}\n</tool_call>",
                            json_quote(name),
                            args_str
                        ));
                    }
                    ToolFamily::Qwen4Xml => {
                        rendered.push_str(&format!("<tool_call>\n<function={name}>\n"));
                        if let Ok(Json::Object(kvs)) = json::parse(&args_str) {
                            for (k, v) in kvs {
                                let val_txt = match v {
                                    Json::String(s) => s,
                                    other => serialize_json(&other),
                                };
                                rendered.push_str(&format!(
                                    "<parameter={k}>\n{val_txt}\n</parameter>\n"
                                ));
                            }
                        }
                        rendered.push_str("</function>\n</tool_call>");
                    }
                    ToolFamily::LlamaPythonTag => {
                        rendered.push_str(&format!(
                            "<|python_tag|>{{\"name\": {}, \"parameters\": {}}}",
                            json_quote(name),
                            args_str
                        ));
                    }
                }
            }
            let mut patched = m.clone();
            patched.content = rendered;
            out.push(patched);
            continue;
        }
        if m.role == "tool" {
            let mut patched = m.clone();
            match family {
                ToolFamily::QwenJson | ToolFamily::Qwen4Xml => {
                    patched.role = "user".into();
                    patched.content = format!("<tool_response>\n{}\n</tool_response>", m.content);
                }
                ToolFamily::LlamaPythonTag => {
                    patched.role = "ipython".into();
                }
            }
            out.push(patched);
            continue;
        }
        out.push(m.clone());
    }

    if tools.is_empty() || *choice == ToolChoice::None {
        return out;
    }

    let tool_specs: Vec<String> = tools
        .iter()
        .map(|t| {
            format!(
                "{{\"type\":\"function\",\"function\":{{\"name\":{},\"description\":{},\"parameters\":{}}}}}",
                json_quote(&t.name),
                json_quote(&t.description),
                serialize_json(&t.parameters)
            )
        })
        .collect();

    let mut sys_block = match family {
        ToolFamily::QwenJson => format!(
            "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n{}\n</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{{\"name\": <function-name>, \"arguments\": <args-json-object>}}\n</tool_call>",
            tool_specs.join("\n")
        ),
        ToolFamily::Qwen4Xml => format!(
            "# Tools\n\nYou have access to the following functions:\n\n<tools>\n{}\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n</function>\n</tool_call>",
            tool_specs.join("\n")
        ),
        ToolFamily::LlamaPythonTag => format!(
            "Environment: ipython\nYou have access to the following functions. To call a function, respond with `<|python_tag|>{{\"name\": \"function_name\", \"parameters\": {{...}}}}`:\n\n{}",
            tool_specs.join("\n")
        ),
    };
    match choice {
        ToolChoice::Required => {
            sys_block.push_str("\n\nIMPORTANT: You MUST call at least one tool in your response.");
        }
        ToolChoice::Named(name) => {
            sys_block.push_str(&format!(
                "\n\nIMPORTANT: You MUST call the function {name:?} in your response."
            ));
        }
        ToolChoice::Auto | ToolChoice::None => {}
    }

    if let Some(first_sys) = out.iter_mut().find(|m| m.role == "system") {
        if !first_sys.content.is_empty() {
            first_sys.content.push_str("\n\n");
        }
        first_sys.content.push_str(&sys_block);
    } else {
        out.insert(
            0,
            ChatMessage {
                role: "system".into(),
                content: sys_block,
                reasoning: String::new(),
                cache_prefix_bytes: None,
            },
        );
    }
    out
}

/// Compile an optional grammar + lazy activation rule when `tool_choice` is `Required`/`Named`
/// or any tool has `strict: true` (`docs/FP_CONTRACT_GRAMMAR_MASK.md` §3).
pub fn compile_tool_grammar(
    tools: &[ToolDef],
    choice: &ToolChoice,
    family: ToolFamily,
) -> Result<Option<(Grammar, GrammarActivation)>> {
    if tools.is_empty() || *choice == ToolChoice::None {
        return Ok(None);
    }
    let forced = matches!(choice, ToolChoice::Required | ToolChoice::Named(_));
    let any_strict = tools.iter().any(|t| t.strict);
    if !forced && !any_strict {
        return Ok(None);
    }

    let active_tools: Vec<&ToolDef> = match choice {
        ToolChoice::Named(want) => tools.iter().filter(|t| &t.name == want).collect(),
        _ => tools.iter().collect(),
    };
    if active_tools.is_empty() {
        return Ok(None);
    }

    // Qwen4 XML forced/strict grammar: `<tool_call>\n<function=NAME>\n...</function>\n</tool_call>`
    if family == ToolFamily::Qwen4Xml {
        let mut fn_alts = Vec::with_capacity(active_tools.len());
        let mut extra_rules = vec![
            r#"q4-val ::= ([^<] | "<" [^/] | "</" [^p] | "</p" [^a] | "</pa" [^r] | "</par" [^a] | "</para" [^m] | "</param" [^e] | "</parame" [^t] | "</paramet" [^e] | "</paramete" [^r] | "</parameter" [^>])*"#.to_string(),
        ];
        for (ti, t) in active_tools.iter().enumerate() {
            let rname = format!("q4fn-{ti}");
            let mut param_names = Vec::new();
            if let Some(Json::Object(entries)) = t.parameters.get("properties") {
                for (k, _) in entries {
                    if !k
                        .chars()
                        .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
                    {
                        return Err(Error::InvalidArgument(format!(
                            "Qwen4 XML tool property name {k:?} must contain only [A-Za-z0-9_-]"
                        )));
                    }
                    param_names.push(format!(
                        "\"<parameter={k}>\\n\" q4-val \"\\n</parameter>\\n\""
                    ));
                }
            }
            let body = if param_names.is_empty() {
                "\"\"".to_string()
            } else {
                format!("({})*", param_names.join(" | "))
            };
            extra_rules.push(format!(
                "{rname} ::= \"<function={}>\\n\" {body} \"</function>\\n\"",
                t.name
            ));
            fn_alts.push(rname);
        }
        let (root_rhs, act) = if forced {
            (
                format!(
                    "\"<tool_call>\\n\" ({}) \"</tool_call>\"",
                    fn_alts.join(" | ")
                ),
                GrammarActivation::OnAnswerStart,
            )
        } else {
            (
                format!("({}) \"</tool_call>\"", fn_alts.join(" | ")),
                GrammarActivation::AfterAnswerTrigger("<tool_call>".into()),
            )
        };
        let src = format!("root ::= {root_rhs}\n{}\n", extra_rules.join("\n"));
        return Ok(Some((compile_gbnf(&src)?, act)));
    }

    // Build unified JSON envelope schema `{"name": ..., "arguments"|"parameters": <tool.parameters>}`
    let arg_key = if family == ToolFamily::LlamaPythonTag {
        "parameters"
    } else {
        "arguments"
    };
    let mut branches = Vec::with_capacity(active_tools.len());
    for t in &active_tools {
        branches.push(Json::Object(vec![
            ("type".into(), Json::String("object".into())),
            (
                "properties".into(),
                Json::Object(vec![
                    (
                        "name".into(),
                        Json::Object(vec![("const".into(), Json::String(t.name.clone()))]),
                    ),
                    (arg_key.into(), t.parameters.clone()),
                ]),
            ),
            (
                "required".into(),
                Json::Array(vec![
                    Json::String("name".into()),
                    Json::String(arg_key.into()),
                ]),
            ),
            ("additionalProperties".into(), Json::Bool(false)),
        ]));
    }
    let union_schema = if branches.len() == 1 {
        branches.swap_remove(0)
    } else {
        Json::Object(vec![("anyOf".into(), Json::Array(branches))])
    };
    let json_grammar = compile_json_schema(&union_schema)?;
    if !forced {
        let trig = match family {
            ToolFamily::QwenJson => "<tool_call>",
            ToolFamily::LlamaPythonTag => "<|python_tag|>",
            ToolFamily::Qwen4Xml => "<tool_call>",
        };
        return Ok(Some((
            json_grammar,
            GrammarActivation::AfterAnswerTrigger(trig.into()),
        )));
    }

    // Forced `tool_choice`: wrap envelope schema with family tag directly from answer start!
    match family {
        ToolFamily::LlamaPythonTag => {
            let wrapped = wrap_schema_in_tags(&union_schema, "<|python_tag|>", "", true)?;
            Ok(Some((wrapped, GrammarActivation::OnAnswerStart)))
        }
        ToolFamily::QwenJson | ToolFamily::Qwen4Xml => {
            let wrapped = wrap_schema_in_tags(&union_schema, "<tool_call>\n", "\n</tool_call>", false)?;
            Ok(Some((wrapped, GrammarActivation::OnAnswerStart)))
        }
    }
}

fn wrap_schema_in_tags(
    schema: &Json,
    open_tag: &str,
    close_tag: &str,
    optional_open: bool,
) -> Result<Grammar> {
    // Validate `schema` with fail-closed `compile_json_schema` first!
    let inner = compile_json_schema(schema)?;
    let mut ops = inner.ops;
    let mut cur_next = ops.len() as u32;
    ops.push(crate::grammar::pda::PdaOp::End);
    for &b in close_tag.as_bytes().iter().rev() {
        let id = ops.len() as u32;
        ops.push(crate::grammar::pda::PdaOp::Bytes {
            set: crate::grammar::ByteSet::singleton(b),
            next: cur_next,
        });
        cur_next = id;
    }
    let call_id = ops.len() as u32;
    ops.push(crate::grammar::pda::PdaOp::RuleRef {
        rule_entry: inner.root_entry,
        ret_next: cur_next,
    });
    cur_next = call_id;
    for &b in open_tag.as_bytes().iter().rev() {
        let id = ops.len() as u32;
        ops.push(crate::grammar::pda::PdaOp::Bytes {
            set: crate::grammar::ByteSet::singleton(b),
            next: cur_next,
        });
        cur_next = id;
    }
    let root_entry = if optional_open && cur_next != call_id {
        let fork_id = ops.len() as u32;
        ops.push(crate::grammar::pda::PdaOp::Fork {
            a: cur_next,
            b: call_id,
        });
        fork_id
    } else {
        cur_next
    };
    let g = Grammar { ops, root_entry };
    let _ = g.start_state()?;
    Ok(g)
}

mod parser;
pub use parser::ToolStreamParser;
