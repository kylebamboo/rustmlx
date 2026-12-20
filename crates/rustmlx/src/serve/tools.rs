//! Native multi-family tool calling for `rustmlx serve`:
//! 1. **Qwen2.5 / Qwen3 / Hermes (`ToolFamily::QwenJson`):** JSON `<tool_call>\n{"name":...,"arguments":{...}}\n</tool_call>` + `<tool_response>` user turns.
//! 2. **Qwen3.5 / Qwen3-Coder / Qwen4 (`ToolFamily::Qwen4Xml`):** XML `<tool_call>\n<function=fn>\n<parameter=k>\nv\n</parameter>\n</function>\n</tool_call>` with schema-guided JSON type coercion.
//! 3. **Llama 3 / Llama 4 (`ToolFamily::LlamaPythonTag`):** `<|python_tag|>{"name":...,"parameters":{...}}` or JSON `{"name":...,"parameters":{...}}` + `ipython` / tool result turns.
//! 4. **Gemma 4 (`ToolFamily::Gemma4`):** `<|tool_call>call:fn{key:<|"|>v<|"|>,n:3}<tool_call|>`.
//! 5. **DeepSeek R1 / V3 (`ToolFamily::DeepSeek`):** `<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>fn\n```json\n{..}\n```<｜tool▁call▁end｜><｜tool▁calls▁end｜>`.
//!    **Kimi K2 / Kimi-Linear (`ToolFamily::Kimi`):** `<|tool_calls_section_begin|><|tool_call_begin|>functions.fn:0<|tool_call_argument_begin|>{..}<|tool_call_end|><|tool_calls_section_end|>`.
//! 6. **GLM 4.5 / 4.7 (`ToolFamily::Glm`):** `<tool_call>fn<arg_key>k</arg_key><arg_value>v</arg_value></tool_call>`.
//! 7. **Mistral (`ToolFamily::Mistral`):** `[TOOL_CALLS]fn[ARGS]{..}` (v11+) or `[TOOL_CALLS][{"name":..,"arguments":{..}}]`.
//!    **MiniCPM5 (`ToolFamily::MiniCpm`):** `<function name="fn"><param name="k">v</param></function>`.
//! 8. **Muse Glimmer (`ToolFamily::MuseAtem`):** `<atem:function_calls>\n<atem:invoke name="fn">\n<atem:parameter name="k">v</atem:parameter>\n</atem:invoke>\n</atem:function_calls>`
//!    on a ` to=fn` message.
//! 9. **Inkling 2 (`ToolFamily::Inkling`):** `fn<|content_invoke_tool_json|>{"name":"fn","args":{..}}` model block.
//!    **gpt-oss (`ToolFamily::Harmony`):** a message to `functions.fn` on the commentary channel, JSON arguments, ended by `<|call|>`.
//!    Harmony message framing (gpt-oss, `ToolFamily::Harmony`): `<|channel|>commentary to=functions.fn <|constrain|>json<|message|>{..}<|call|>`.
//! 10. **Anything else (`ToolFamily::Generic`):** the Qwen JSON `<tool_call>` format, declared via a
//!     polyfilled system prompt because the chat template has no `tools` support.
//!
//! Includes `tools` / `tool_choice` / `parallel_tool_calls` parsing, strict tool-call grammar
//! compilation, prompt injection, and incremental streaming `ToolStreamParser` emitting OpenAI
//! `tool_calls` deltas.

use super::chat::{ChatMessage, json_quote};
use crate::grammar::cached_compile_json_schema;
use crate::json::Json;
use crate::tokenizer::Tokenizer;
use crate::{Error, Result};

/// Supported native tool-calling model families.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ToolFamily {
    /// Qwen2.5 / Qwen3 / Hermes ChatML `<tool_call>{"name":...,"arguments":{...}}</tool_call>`.
    QwenJson,
    /// Qwen3.5 / Qwen3-Coder / Qwen4 ChatML `<tool_call><function=fn><parameter=k>v</parameter></function></tool_call>`.
    Qwen4Xml,
    /// Llama 3 / Llama 4 `<|python_tag|>{"name":...,"parameters":{...}}`.
    LlamaPythonTag,
    /// Gemma 4 `<|tool_call>call:fn{k:v}<tool_call|>`.
    Gemma4,
    /// DeepSeek R1 / V3 `<｜tool▁call▁begin｜>function<｜tool▁sep｜>fn ...`.
    DeepSeek,
    /// Kimi K2 / Kimi-Linear `<|tool_calls_section_begin|><|tool_call_begin|>functions.fn:0<|tool_call_argument_begin|>{..}<|tool_call_end|>`.
    Kimi,
    /// GLM 4.5 / 4.7 `<tool_call>fn<arg_key>k</arg_key><arg_value>v</arg_value></tool_call>`.
    Glm,
    /// Mistral `[TOOL_CALLS]`: `args_tag` selects v11+ `fn[ARGS]{..}` over the v3 JSON array.
    Mistral { args_tag: bool },
    /// Muse Glimmer ATEM `<atem:function_calls><atem:invoke name="fn">..</atem:invoke></atem:function_calls>`.
    MuseAtem,
    /// Inkling 2 `fn<|content_invoke_tool_json|>{"name":"fn","args":{..}}`.
    Inkling,
    /// gpt-oss Harmony: a `to=functions.NAME` message, `<|channel|>commentary to=functions.NAME <|constrain|>json<|message|>{..}<|call|>`.
    Harmony,
    /// MiniCPM5 `<function name="fn"><param name="k">v</param></function>` (CDATA for values with `<`, `&` or a newline).
    MiniCpm,
    /// Templates without tool support: Qwen JSON `<tool_call>` + a polyfilled system prompt.
    Generic,
}

impl ToolFamily {
    /// Pick the tool-call format from the tokenizer's special tokens (and, as a last resort,
    /// whether its chat template declares `tools` at all).
    pub fn detect(tok: &Tokenizer, is_qwen4: bool) -> Self {
        let has = |t: &str| tok.token_to_id(t).is_some();
        let templates = [tok.chat_template(), tok.chat_template_variant("tool_use")];
        let any_template = |f: &dyn Fn(&str) -> bool| templates.into_iter().flatten().any(f);
        if any_template(&|t: &str| t.contains("<function name=") && t.contains("<param name=")) {
            Self::MiniCpm
        } else if is_qwen4 || any_template(&template_uses_xml_calls) {
            Self::Qwen4Xml
        } else if any_template(&|t: &str| t.contains("<atem:function_calls>")) {
            Self::MuseAtem
        } else if has("<|constrain|>") && has("<|channel|>") && has("<|call|>") && has("<|start|>") {
            Self::Harmony
        } else if has(format::INKLING_INVOKE) && has("<|message_model|>") {
            Self::Inkling
        } else if has("<|tool_call>") && has("<tool_call|>") {
            Self::Gemma4
        } else if has(format::KIMI_CALLS_BEGIN) && has(format::KIMI_CALL_BEGIN) {
            Self::Kimi
        } else if has(format::DS_CALLS_BEGIN) || has("<｜Assistant｜>") {
            Self::DeepSeek
        } else if has("<arg_key>") && has("<arg_value>") {
            Self::Glm
        } else if has(format::MISTRAL_CALLS) {
            Self::Mistral { args_tag: has("[ARGS]") }
        } else if has("<|python_tag|>") || has("<|start_header_id|>") || has("<|header_start|>") {
            // Llama-3 ChatML fine-tunes (Hermes 3) keep the Llama special tokens but call tools
            // with `<tool_call>` JSON, which their templates spell out.
            if any_template(&|t: &str| t.contains("<tool_call>")) {
                Self::QwenJson
            } else {
                Self::LlamaPythonTag
            }
        } else if has("<|im_start|>")
            || has("<tool_call>")
            || tok.chat_template().is_some_and(template_mentions_tools)
        {
            // XML calls glued without newlines (the construction `template_uses_xml_calls`
            // leaves out): the reference derives a parser from the template that reads them, so
            // take either body (grammar and trigger stay the JSON ones).
            if any_template(&template_glues_xml_calls) { Self::Generic } else { Self::QwenJson }
        } else {
            Self::Generic
        }
    }

    /// Family-specific stream-decoder settings for a request with active tools: Qwen XML,
    /// Gemma 4 and Mistral calls may open inside an unclosed thought, which then ends at the call marker.
    /// Muse / Inkling write one call per assistant message, so with `multi_message` (no grammar
    /// on the request) a message that carried a call no longer ends generation.
    pub fn configure_decoder(self, decoder: &mut super::chat::TokenStreamDecoder, multi_message: bool) {
        match self {
            Self::Qwen4Xml => decoder.end_think_at("<tool_call>"),
            Self::Gemma4 => decoder.end_think_at(format::GEMMA_OPEN),
            Self::Mistral { .. } => decoder.end_think_at(format::MISTRAL_CALLS),
            Self::MuseAtem | Self::Inkling if multi_message => decoder.continue_after_tool_message(),
            Self::Harmony => decoder.harmony_tools(),
            _ => {}
        }
    }

    /// Default for `parallel_tool_calls` when the request does not set it: Llama's
    /// `<|python_tag|>` format carries exactly one call per turn.
    pub fn default_parallel(self) -> bool {
        !self.single_call()
    }

    /// Formats whose turn carries exactly one call: Llama's `<|python_tag|>`, and gpt-oss, where
    /// the `<|call|>` that ends a call message ends the turn.
    pub fn single_call(self) -> bool {
        matches!(self, Self::LlamaPythonTag | Self::Harmony)
    }
}

/// Whether a chat template writes XML calls with no newline between the tags
/// (`'<tool_call><function=' ~ tool_call.name ~ '>'`).
fn template_glues_xml_calls(src: &str) -> bool {
    src.contains("'<tool_call><function=' ~ tool_call.name ~ '>'")
}

/// Whether a chat template writes Qwen XML calls (`<tool_call>\n<function=fn>\n<parameter=k>`):
/// Qwen3.5, Qwen3-Coder, Qwen4 and Nemotron Nano 3 templates. Templates that glue
/// `<tool_call><function=` without the newline use another layout and do not count.
pub fn template_uses_xml_calls(src: &str) -> bool {
    src.contains("<tool_call>")
        && src.contains("<function=")
        && src.contains("<parameter=")
        && !src.contains("'<tool_call><function=' ~ tool_call.name ~ '>'")
}

/// Whether a Jinja chat template reads a `tools` variable (a whole-word `tools`, so
/// `tool_calls` alone does not count).
pub fn template_mentions_tools(src: &str) -> bool {
    let is_ident = |c: char| c.is_ascii_alphanumeric() || c == '_';
    src.match_indices("tools").any(|(i, m)| {
        !src[..i].chars().next_back().is_some_and(is_ident)
            && !src[i + m.len()..].chars().next().is_some_and(is_ident)
    })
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
                let _ = cached_compile_json_schema(&parameters)?;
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

/// The request's explicit parallel-call setting: OpenAI `parallel_tool_calls` or Anthropic
/// `tool_choice.disable_parallel_tool_use` (negated). `None` when the request leaves it unset.
pub fn parse_parallel_tool_calls(root: &Json) -> Option<bool> {
    if let Some(b) = root.get("parallel_tool_calls").and_then(Json::as_bool) {
        return Some(b);
    }
    root.get("tool_choice")
        .and_then(|c| c.get("disable_parallel_tool_use"))
        .and_then(Json::as_bool)
        .map(|disable| !disable)
}

/// One tool call from an assistant history message: `(name, JSON arguments text)`.
fn history_call(tc: &Json) -> (String, String) {
    let fn_obj = tc.get("function").unwrap_or(tc);
    let name = fn_obj.get("name").and_then(Json::as_str).unwrap_or("tool").to_string();
    let args = match fn_obj.get("arguments").or_else(|| fn_obj.get("input")) {
        Some(Json::String(s)) => s.clone(),
        Some(other) => serialize_json(other),
        None => "{}".into(),
    };
    (name, args)
}

/// The tool-declaration system block for `family`, or `None` when no tool is active.
pub fn tool_system_block(tools: &[ToolDef], choice: &ToolChoice, family: ToolFamily) -> Option<String> {
    if tools.is_empty() || *choice == ToolChoice::None {
        return None;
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
    let mut sys_block = format::system_block(family, &tool_specs.join("\n"));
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
    Some(sys_block)
}

/// Append `block` to the first `system` message, or insert a new leading one.
pub fn merge_system_block(out: &mut Vec<ChatMessage>, block: &str) {
    if let Some(first_sys) = out.iter_mut().find(|m| m.role == "system") {
        if !first_sys.content.is_empty() {
            first_sys.content.push_str("\n\n");
        }
        first_sys.content.push_str(block);
    } else {
        out.insert(
            0,
            ChatMessage {
                role: "system".into(),
                content: block.to_string(),
                reasoning: String::new(),
                cache_prefix_bytes: None,
            },
        );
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

    // calls rendered so far: Kimi numbers its call ids over the whole conversation, whatever ids the
    // client gave them; `kimi_ids` maps a client id to the one in the prompt
    let mut calls_so_far = 0usize;
    let mut kimi_ids: Vec<(&str, String)> = Vec::new();
    for (idx, m) in messages.iter().enumerate() {
        let raw_item = raw_arr.and_then(|a| a.get(idx));
        if m.role == "assistant"
            && let Some(tc_arr) = raw_item.and_then(|it| it.get("tool_calls")).and_then(Json::as_array)
            && !tc_arr.is_empty()
        {
            let calls: Vec<(String, String)> = tc_arr.iter().map(history_call).collect();
            let mut rendered = m.content.clone();
            if !rendered.is_empty() && !rendered.ends_with('\n') {
                rendered.push('\n');
            }
            rendered.push_str(&format::render_calls_from(family, &calls, calls_so_far));
            for (k, (tc, (name, _))) in tc_arr.iter().zip(&calls).enumerate() {
                if let Some(id) = tc.get("id").and_then(Json::as_str) {
                    kimi_ids.push((id, format!("functions.{name}:{}", calls_so_far + k)));
                }
            }
            calls_so_far += calls.len();
            let mut patched = m.clone();
            patched.content = rendered;
            out.push(patched);
            continue;
        }
        if m.role == "tool" {
            // the result's function: its own `name`, else the call of that `tool_call_id` earlier in the history
            let called = || {
                let id = raw_item?.get("tool_call_id").and_then(Json::as_str)?;
                raw_arr?.iter().take(idx).filter_map(|it| it.get("tool_calls").and_then(Json::as_array)).flatten().find_map(|tc| {
                    (tc.get("id").and_then(Json::as_str) == Some(id)).then(|| tc.get("function").unwrap_or(tc).get("name").and_then(Json::as_str)).flatten()
                })
            };
            let name = raw_item.and_then(|it| it.get("name")).and_then(Json::as_str).or_else(called).unwrap_or("tool");
            // Kimi's result header names the call by the id the prompt gave it
            let sent = raw_item.and_then(|it| it.get("tool_call_id")).and_then(Json::as_str);
            let call_id = sent.and_then(|id| kimi_ids.iter().find(|(k, _)| *k == id).map(|(_, v)| v.as_str()).or(id.starts_with("functions.").then_some(id)));
            let (role, content) = format::render_result(family, name, call_id, &m.content);
            let mut patched = m.clone();
            patched.role = role.into();
            patched.content = content;
            out.push(patched);
            continue;
        }
        out.push(m.clone());
    }

    if let Some(block) = tool_system_block(tools, choice, family) {
        merge_system_block(&mut out, &block);
    }
    out
}

pub mod format;
pub mod opener;
mod grammar;
pub use grammar::{compile_tool_grammar, compile_tool_grammar_with};
mod harmony;
mod parser;
mod regions;
pub use parser::ToolStreamParser;
