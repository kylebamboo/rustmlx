//! Per-family tool-call wire text: special-token names, history call / result rendering, the
//! tool-declaration system block, and family-specific call ids.

use super::{ToolFamily, serialize_json};
use crate::json::{self, Json};
use crate::serve::chat::json_quote;

/// DeepSeek R1 / V3 tool-call special tokens.
pub const DS_CALLS_BEGIN: &str = "<｜tool▁calls▁begin｜>";
pub const DS_CALLS_END: &str = "<｜tool▁calls▁end｜>";
pub const DS_CALL_BEGIN: &str = "<｜tool▁call▁begin｜>";
pub const DS_CALL_END: &str = "<｜tool▁call▁end｜>";
pub const DS_SEP: &str = "<｜tool▁sep｜>";
/// Kimi K2 / Kimi-Linear tool-call special tokens.
pub const KIMI_CALLS_BEGIN: &str = "<|tool_calls_section_begin|>";
pub const KIMI_CALLS_END: &str = "<|tool_calls_section_end|>";
pub const KIMI_CALL_BEGIN: &str = "<|tool_call_begin|>";
pub const KIMI_ARG_BEGIN: &str = "<|tool_call_argument_begin|>";
pub const KIMI_CALL_END: &str = "<|tool_call_end|>";
/// Inkling 2 tool-invocation content token.
pub const INKLING_INVOKE: &str = "<|content_invoke_tool_json|>";
/// gpt-oss Harmony: what the stream decoder writes in front of a tool-call message body
/// (`HARMONY_OPEN name HARMONY_SEP {args}`), private-use characters so that model text cannot spell it.
pub const HARMONY_OPEN: &str = "\u{E000}call:";
pub const HARMONY_SEP: &str = "\u{E001}";
/// Records the built-in Harmony layout reads from a message: a call is `HARMONY_CALL_MARK name
/// HARMONY_FIELD_MARK arguments` (after the text, one per call), a result is a `functions`-role message
/// `name HARMONY_FIELD_MARK content`.
pub const HARMONY_CALL_MARK: &str = "\u{1e}";
pub const HARMONY_FIELD_MARK: &str = "\u{1f}";
/// MiniCPM5 call open marker (the call ends at `</function>`).
pub const MINICPM_OPEN: &str = "<function name=\"";
/// Muse ATEM call block delimiters.
pub const ATEM_OPEN: &str = "<atem:function_calls>";
pub const ATEM_CLOSE: &str = "</atem:function_calls>";
/// Gemma 4 tool-call delimiters and string quote token.
/// Mistral's call marker (a special token).
pub const MISTRAL_CALLS: &str = "[TOOL_CALLS]";

pub const GEMMA_OPEN: &str = "<|tool_call>";
pub const GEMMA_CLOSE: &str = "<tool_call|>";
pub const GEMMA_QUOTE: &str = "<|\"|>";

/// Render a JSON value in Gemma 4's argument syntax: bare keys, `<|"|>`-quoted strings.
pub fn gemma_value(v: &Json, out: &mut String) {
    match v {
        Json::String(s) => {
            out.push_str(GEMMA_QUOTE);
            out.push_str(s);
            out.push_str(GEMMA_QUOTE);
        }
        Json::Object(kvs) => {
            out.push('{');
            for (i, (k, val)) in kvs.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                out.push_str(k);
                out.push(':');
                gemma_value(val, out);
            }
            out.push('}');
        }
        Json::Array(items) => {
            out.push('[');
            for (i, val) in items.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                gemma_value(val, out);
            }
            out.push(']');
        }
        other => out.push_str(&serialize_json(other)),
    }
}

fn args_object(args_json: &str) -> Vec<(String, Json)> {
    match json::parse(args_json) {
        Ok(Json::Object(kvs)) => kvs,
        _ => Vec::new(),
    }
}

/// Render one assistant turn's tool calls (`(name, JSON arguments text)`) in `family`'s format.
pub fn render_calls(family: ToolFamily, calls: &[(String, String)]) -> String {
    render_calls_from(family, calls, 0)
}

/// [`render_calls`] with call ids numbered from `first` (Kimi's `functions.NAME:IDX` ids count the
/// calls of the whole conversation).
pub fn render_calls_from(family: ToolFamily, calls: &[(String, String)], first: usize) -> String {
    let mut out = String::new();
    match family {
        ToolFamily::DeepSeek => {
            out.push_str(DS_CALLS_BEGIN);
            for (i, (name, args)) in calls.iter().enumerate() {
                if i > 0 {
                    out.push('\n');
                }
                out.push_str(&format!(
                    "{DS_CALL_BEGIN}function{DS_SEP}{name}\n```json\n{args}\n```{DS_CALL_END}"
                ));
            }
            out.push_str(DS_CALLS_END);
            return out;
        }
        ToolFamily::Kimi => {
            out.push_str(KIMI_CALLS_BEGIN);
            for (i, (name, args)) in calls.iter().enumerate() {
                out.push_str(&format!("{KIMI_CALL_BEGIN}functions.{name}:{}{KIMI_ARG_BEGIN}{args}{KIMI_CALL_END}", first + i));
            }
            out.push_str(KIMI_CALLS_END);
            return out;
        }
        ToolFamily::Mistral { args_tag: false } => {
            let items: Vec<String> = calls
                .iter()
                .map(|(name, args)| format!("{{\"name\": {}, \"arguments\": {args}}}", json_quote(name)))
                .collect();
            return format!("[TOOL_CALLS][{}]", items.join(", "));
        }
        _ => {}
    }
    for (i, (name, args)) in calls.iter().enumerate() {
        if i > 0 && !matches!(family, ToolFamily::Gemma4 | ToolFamily::Mistral { .. } | ToolFamily::Inkling) {
            out.push('\n');
        }
        match family {
            ToolFamily::QwenJson | ToolFamily::Generic => out.push_str(&format!(
                "<tool_call>\n{{\"name\": {}, \"arguments\": {args}}}\n</tool_call>",
                json_quote(name)
            )),
            ToolFamily::MuseAtem => {
                out.push_str(&format!("{ATEM_OPEN}\n<atem:invoke name=\"{name}\">\n"));
                for (k, v) in args_object(args) {
                    let val_txt = match v {
                        Json::String(s) => s,
                        other => serialize_json(&other),
                    };
                    out.push_str(&format!("<atem:parameter name=\"{k}\">{val_txt}</atem:parameter>\n"));
                }
                out.push_str(&format!("</atem:invoke>\n{ATEM_CLOSE}"));
            }
            ToolFamily::Inkling => out.push_str(&format!(
                "{name}{INKLING_INVOKE}{{\"name\":{},\"args\":{args}}}",
                json_quote(name)
            )),
            ToolFamily::Qwen4Xml => {
                out.push_str(&format!("<tool_call>\n<function={name}>\n"));
                for (k, v) in args_object(args) {
                    let val_txt = match v {
                        Json::String(s) => s,
                        other => serialize_json(&other),
                    };
                    out.push_str(&format!("<parameter={k}>\n{val_txt}\n</parameter>\n"));
                }
                out.push_str("</function>\n</tool_call>");
            }
            ToolFamily::LlamaPythonTag => out.push_str(&format!(
                "<|python_tag|>{{\"name\": {}, \"parameters\": {args}}}",
                json_quote(name)
            )),
            ToolFamily::Gemma4 => {
                out.push_str(&format!("{GEMMA_OPEN}call:{name}"));
                gemma_value(&Json::Object(args_object(args)), &mut out);
                out.push_str(GEMMA_CLOSE);
            }
            ToolFamily::MiniCpm => {
                out.push_str(&format!("<function name=\"{name}\">"));
                for (k, v) in args_object(args) {
                    let val_txt = match v {
                        Json::String(s) => s,
                        other => serialize_json(&other),
                    };
                    let val_txt = if val_txt.contains(['<', '&', '\n']) { format!("<![CDATA[{}]]>", val_txt.replace("]]>", "]]]]><![CDATA[>")) } else { val_txt };
                    out.push_str(&format!("<param name=\"{k}\">{val_txt}</param>"));
                }
                out.push_str("</function>");
            }
            ToolFamily::Glm => {
                out.push_str(&format!("<tool_call>{name}"));
                for (k, v) in args_object(args) {
                    let val_txt = match v {
                        Json::String(s) => s,
                        other => serialize_json(&other),
                    };
                    out.push_str(&format!("<arg_key>{k}</arg_key><arg_value>{val_txt}</arg_value>"));
                }
                out.push_str("</tool_call>");
            }
            ToolFamily::Mistral { .. } => out.push_str(&format!("[TOOL_CALLS]{name}[ARGS]{args}")),
            // the built-in Harmony layout (`chat/template.rs`) writes the messages: it reads these records
            ToolFamily::Harmony => out.push_str(&format!("{HARMONY_CALL_MARK}{name}{HARMONY_FIELD_MARK}{args}")),
            ToolFamily::DeepSeek | ToolFamily::Kimi => {}
        }
    }
    out
}

/// Render one `tool` result message as `(role, content)` for the built-in (non-Jinja) formatter.
/// `call_id` is the `tool_call_id` of the call the result answers, when the request names it.
pub fn render_result(family: ToolFamily, name: &str, call_id: Option<&str>, content: &str) -> (&'static str, String) {
    match family {
        ToolFamily::LlamaPythonTag => ("ipython", content.to_string()),
        ToolFamily::Gemma4 => {
            let mut out = format!("<|tool_response>response:{name}{{value:");
            gemma_value(&Json::String(content.to_string()), &mut out);
            out.push_str("}<tool_response|>");
            ("user", out)
        }
        ToolFamily::DeepSeek => (
            "user",
            format!("<｜tool▁outputs▁begin｜><｜tool▁output▁begin｜>{content}<｜tool▁output▁end｜><｜tool▁outputs▁end｜>"),
        ),
        ToolFamily::Mistral { .. } => (
            "user",
            format!("[TOOL_RESULTS]{{\"content\": {}}}[/TOOL_RESULTS]", json_quote(content)),
        ),
        ToolFamily::MuseAtem => ("user", format!("<tool_output name=\"{name}\">\n{content}\n</tool_output>")),
        ToolFamily::Harmony => ("functions", format!("{name}{HARMONY_FIELD_MARK}{content}")),
        ToolFamily::Kimi => ("tool", format!("## Return of {}\n{content}", call_id.map_or_else(|| format!("functions.{name}:0"), str::to_string))),
        ToolFamily::QwenJson | ToolFamily::Qwen4Xml | ToolFamily::MiniCpm | ToolFamily::Glm | ToolFamily::Inkling | ToolFamily::Generic => {
            ("user", format!("<tool_response>\n{content}\n</tool_response>"))
        }
    }
}

/// The family-specific tool-declaration system prompt around the newline-joined `specs`.
pub fn system_block(family: ToolFamily, specs: &str) -> String {
    match family {
        ToolFamily::QwenJson | ToolFamily::Generic => format!(
            "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n{specs}\n</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{{\"name\": <function-name>, \"arguments\": <args-json-object>}}\n</tool_call>"
        ),
        ToolFamily::Qwen4Xml => format!(
            "# Tools\n\nYou have access to the following functions:\n\n<tools>\n{specs}\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n</function>\n</tool_call>"
        ),
        ToolFamily::LlamaPythonTag => format!(
            "Environment: ipython\nYou have access to the following functions. To call a function, respond with `<|python_tag|>{{\"name\": \"function_name\", \"parameters\": {{...}}}}`:\n\n{specs}"
        ),
        ToolFamily::Gemma4 => format!(
            "You have access to the following functions:\n{specs}\n\nTo call a function, reply with {GEMMA_OPEN}call:function_name{{key:value}}{GEMMA_CLOSE}, quoting string values as {GEMMA_QUOTE}text{GEMMA_QUOTE}."
        ),
        ToolFamily::DeepSeek => format!(
            "## Tools\n\nYou have access to the following tools:\n\n{specs}\n\nTo call tools, reply exactly in this format, one {DS_CALL_BEGIN}...{DS_CALL_END} block per call:\n{DS_CALLS_BEGIN}{DS_CALL_BEGIN}function{DS_SEP}function_name\n```json\n{{\"arg\": \"value\"}}\n```{DS_CALL_END}{DS_CALLS_END}"
        ),
        ToolFamily::Kimi => format!(
            "## Tools\n\nYou have access to the following tools, as JSON schemas:\n{specs}\n\nTo call a tool, reply with {KIMI_CALLS_BEGIN}{KIMI_CALL_BEGIN}functions.function_name:0{KIMI_ARG_BEGIN}{{\"arg\": \"value\"}}{KIMI_CALL_END}{KIMI_CALLS_END}, one {KIMI_CALL_BEGIN}...{KIMI_CALL_END} block per call."
        ),
        ToolFamily::Glm => format!(
            "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n{specs}\n</tools>\n\nFor each function call, output the function name and arguments within the following XML format:\n<tool_call>{{function-name}}<arg_key>{{arg-key-1}}</arg_key><arg_value>{{arg-value-1}}</arg_value>...</tool_call>"
        ),
        ToolFamily::MiniCpm => format!(
            "# Tools\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n{specs}\n</tools>\n\nTo call a function, return <function name=\"function-name\"><param name=\"param-name\">param-value</param></function>; wrap a value containing <, & or a newline in <![CDATA[...]]>."
        ),
        ToolFamily::MuseAtem => format!(
            "Functions, as JSON schemas:\n{specs}\n\nCall one with a \"{ATEM_OPEN}\" block:\n{ATEM_OPEN}\n<atem:invoke name=\"$NAME\">\n<atem:parameter name=\"$KEY\">$VALUE</atem:parameter>\n...\n</atem:invoke>\n{ATEM_CLOSE}"
        ),
        ToolFamily::Inkling => format!(
            "You have access to the following functions:\n{specs}\n\nTo call a function, write its name, then {INKLING_INVOKE}{{\"name\": \"function_name\", \"args\": {{...}}}}."
        ),
        ToolFamily::Harmony => format!(
            "# Tools\n\nYou have access to the following functions:\n{specs}\n\nCalls to these tools must go to the commentary channel: 'functions'."
        ),
        ToolFamily::Mistral { args_tag: true } => format!(
            "[AVAILABLE_TOOLS][{}][/AVAILABLE_TOOLS]\nTo call a function, reply with [TOOL_CALLS]function_name[ARGS]{{\"arg\": \"value\"}}.",
            specs.replace('\n', ", ")
        ),
        ToolFamily::Mistral { args_tag: false } => format!(
            "[AVAILABLE_TOOLS][{}][/AVAILABLE_TOOLS]\nTo call functions, reply with [TOOL_CALLS][{{\"name\": \"function_name\", \"arguments\": {{...}}}}].",
            specs.replace('\n', ", ")
        ),
    }
}

/// Response tool-call id for call `index` of request `req_id`. Mistral chat templates reject
/// any id that is not exactly 9 ASCII alphanumerics, so that family gets a hashed base-62 id.
pub fn call_id(family: ToolFamily, req_id: u64, index: usize) -> String {
    if !matches!(family, ToolFamily::Mistral { .. }) {
        return format!("call_rx_{req_id}_{index}");
    }
    const ALPHABET: &[u8; 62] = b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";
    // splitmix64 over (req_id, index): distinct, well-mixed ids per call.
    let mut z = req_id
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(index as u64)
        .wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    (0..9)
        .map(|_| {
            let c = ALPHABET[(z % 62) as usize] as char;
            z /= 62;
            c
        })
        .collect()
}
