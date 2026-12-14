//! Incremental streaming parser (`ToolStreamParser`) splitting answer-channel text into
//! `(content_delta, Vec<ToolCallDelta>)` across Qwen2.5/3/3.5 JSON `<tool_call>`, Qwen4 XML
//! `<tool_call><function=...>`, and Llama 3/4 `<|python_tag|>`.

use super::{ParsedToolCall, ToolCallDelta, ToolDef, ToolFamily, serialize_json};
use crate::json::{self, Json};
use crate::serve::chat::json_quote;

fn coerce_qwen4_param_value(raw_val: &str, param_schema: Option<&Json>) -> String {
    let trimmed = raw_val.trim();
    let want_ty = param_schema
        .and_then(|s| s.get("type"))
        .and_then(Json::as_str);
    match want_ty {
        Some("string") => json_quote(trimmed),
        Some("integer" | "number") => {
            if trimmed.parse::<f64>().is_ok_and(f64::is_finite) {
                trimmed.to_string()
            } else {
                json_quote(trimmed)
            }
        }
        Some("boolean") => {
            if trimmed.eq_ignore_ascii_case("true") {
                "true".into()
            } else if trimmed.eq_ignore_ascii_case("false") {
                "false".into()
            } else {
                json_quote(trimmed)
            }
        }
        Some("array" | "object") => {
            if let Ok(parsed) = json::parse(trimmed) {
                serialize_json(&parsed)
            } else {
                json_quote(trimmed)
            }
        }
        _ => {
            if matches!(trimmed, "true" | "false" | "null")
                || trimmed.parse::<i64>().is_ok()
                || ((trimmed.starts_with('{') || trimmed.starts_with('['))
                    && json::parse(trimmed).is_ok())
            {
                trimmed.to_string()
            } else {
                json_quote(trimmed)
            }
        }
    }
}

fn parse_qwen4_xml_block(block: &str, tools: &[ToolDef]) -> Option<(String, String)> {
    let fn_start = block.find("<function=")?;
    let after_fn = &block[fn_start + "<function=".len()..];
    let fn_close = after_fn.find('>')?;
    let fn_name = after_fn[..fn_close].trim().to_string();
    let body_end = after_fn.find("</function>").unwrap_or(after_fn.len());
    let mut rest = &after_fn[fn_close + 1..body_end];
    let tool_def = tools.iter().find(|t| t.name == fn_name);

    let mut members = Vec::new();
    while let Some(p_open) = rest.find("<parameter=") {
        let after_p = &rest[p_open + "<parameter=".len()..];
        let Some(p_gt) = after_p.find('>') else {
            break;
        };
        let p_name = after_p[..p_gt].trim();
        let val_region = &after_p[p_gt + 1..];
        let Some(p_end) = val_region.find("</parameter>") else {
            break;
        };
        let raw_val = &val_region[..p_end];
        let p_schema = tool_def
            .and_then(|td| td.parameters.get("properties"))
            .and_then(|pr| pr.get(p_name));
        let json_val = coerce_qwen4_param_value(raw_val, p_schema);
        members.push(format!("{}:{}", json_quote(p_name), json_val));
        rest = &val_region[p_end + "</parameter>".len()..];
    }
    Some((fn_name, format!("{{{}}}", members.join(","))))
}

fn parse_json_call_envelope(raw: &str) -> Option<(String, String)> {
    let parsed = json::parse(raw.trim()).ok()?;
    let name = parsed.get("name")?.as_str()?.to_string();
    let args_val = parsed
        .get("arguments")
        .or_else(|| parsed.get("parameters"))?;
    let args_json = match args_val {
        Json::String(s) => s.clone(),
        other => serialize_json(other),
    };
    Some((name, args_json))
}

/// Incremental streaming parser splitting answer-channel text into `(content_delta, Vec<ToolCallDelta>)`.
pub struct ToolStreamParser {
    enabled: bool,
    family: ToolFamily,
    tools: Vec<ToolDef>,
    req_id: u64,
    buf: String,
    in_tag_call: bool,
    in_python_tag: bool,
    calls: Vec<ParsedToolCall>,
    next_idx: usize,
}

impl ToolStreamParser {
    pub fn new(enabled: bool, family: ToolFamily, tools: Vec<ToolDef>, req_id: u64) -> Self {
        Self {
            enabled,
            family,
            tools,
            req_id,
            buf: String::new(),
            in_tag_call: false,
            in_python_tag: false,
            calls: Vec::new(),
            next_idx: 0,
        }
    }

    pub fn has_tool_calls(&self) -> bool {
        !self.calls.is_empty()
    }

    pub fn completed_calls(&self) -> &[ParsedToolCall] {
        &self.calls
    }

    fn emit_parsed_call(
        &mut self,
        name: String,
        args_json: String,
        deltas: &mut Vec<ToolCallDelta>,
    ) {
        let index = self.next_idx;
        self.next_idx += 1;
        let id = format!("call_rx_{}_{}", self.req_id, index);
        self.calls.push(ParsedToolCall {
            id: id.clone(),
            name: name.clone(),
            arguments_json: args_json.clone(),
        });
        deltas.push(ToolCallDelta {
            index,
            id: Some(id),
            name: Some(name),
            arguments_delta: String::new(),
        });
        if !args_json.is_empty() {
            deltas.push(ToolCallDelta {
                index,
                id: None,
                name: None,
                arguments_delta: args_json,
            });
        }
    }

    /// Push newly decoded answer-channel `content_delta`, holding back any partial `<tool_call>` /
    /// `<|python_tag|>` tag so raw XML/tags never leak into `content`.
    pub fn push(&mut self, text: &str) -> (String, Vec<ToolCallDelta>) {
        if !self.enabled || text.is_empty() {
            return (text.to_string(), Vec::new());
        }
        self.buf.push_str(text);
        let mut out_content = String::new();
        let mut deltas = Vec::new();

        loop {
            if self.in_python_tag {
                if let Some((name, args)) = parse_json_call_envelope(&self.buf) {
                    self.buf.clear();
                    self.in_python_tag = false;
                    self.emit_parsed_call(name, args, &mut deltas);
                }
                break;
            }
            if self.in_tag_call {
                const CLOSE: &str = "</tool_call>";
                if let Some(pos) = self.buf.find(CLOSE) {
                    let inner = self.buf[..pos].to_string();
                    self.buf.drain(..pos + CLOSE.len());
                    if self.buf.starts_with('\n') {
                        self.buf.drain(..1);
                    }
                    self.in_tag_call = false;
                    let parsed = match self.family {
                        ToolFamily::Qwen4Xml => parse_qwen4_xml_block(&inner, &self.tools)
                            .or_else(|| parse_json_call_envelope(&inner)),
                        _ => parse_json_call_envelope(&inner)
                            .or_else(|| parse_qwen4_xml_block(&inner, &self.tools)),
                    };
                    if let Some((name, args)) = parsed {
                        self.emit_parsed_call(name, args, &mut deltas);
                    } else {
                        out_content.push_str("<tool_call>");
                        out_content.push_str(&inner);
                        out_content.push_str("</tool_call>");
                    }
                    continue;
                }
                break;
            }

            const OPEN_TC: &str = "<tool_call>";
            const OPEN_PY: &str = "<|python_tag|>";
            let p_tc = self.buf.find(OPEN_TC);
            let p_py = self.buf.find(OPEN_PY);
            let first = match (p_tc, p_py) {
                (Some(a), Some(b)) => {
                    if a <= b {
                        Some((a, OPEN_TC, false))
                    } else {
                        Some((b, OPEN_PY, true))
                    }
                }
                (Some(a), None) => Some((a, OPEN_TC, false)),
                (None, Some(b)) => Some((b, OPEN_PY, true)),
                (None, None) => None,
            };

            if let Some((pos, tag, is_py)) = first {
                out_content.push_str(&self.buf[..pos]);
                self.buf.drain(..pos + tag.len());
                if is_py {
                    self.in_python_tag = true;
                } else {
                    self.in_tag_call = true;
                }
                continue;
            }

            if self.family == ToolFamily::LlamaPythonTag && self.buf.trim_start().starts_with('{') {
                if let Some((name, args)) = parse_json_call_envelope(&self.buf)
                    && self.tools.iter().any(|t| t.name == name)
                {
                    self.buf.clear();
                    self.emit_parsed_call(name, args, &mut deltas);
                }
                break;
            }

            let hold = [OPEN_TC, OPEN_PY]
                .iter()
                .map(|needle| {
                    let max_k = self.buf.len().min(needle.len() - 1);
                    (1..=max_k)
                        .rev()
                        .find(|&k| {
                            self.buf.is_char_boundary(self.buf.len() - k)
                                && self.buf[self.buf.len() - k..] == needle[..k]
                        })
                        .unwrap_or(0)
                })
                .max()
                .unwrap_or(0);
            let safe = self.buf.len() - hold;
            if safe > 0 {
                out_content.push_str(&self.buf[..safe]);
                self.buf.drain(..safe);
            }
            break;
        }
        (out_content, deltas)
    }

    /// Flush remaining buffered text on EOS / length termination.
    pub fn finish(&mut self) -> (String, Vec<ToolCallDelta>) {
        if !self.enabled || self.buf.is_empty() {
            return (std::mem::take(&mut self.buf), Vec::new());
        }
        let rest = std::mem::take(&mut self.buf);
        let mut deltas = Vec::new();
        if (self.in_python_tag || self.family == ToolFamily::LlamaPythonTag)
            && let Some((name, args)) = parse_json_call_envelope(&rest)
        {
            self.in_python_tag = false;
            self.emit_parsed_call(name, args, &mut deltas);
            return (String::new(), deltas);
        }
        if self.in_tag_call {
            self.in_tag_call = false;
            let parsed = match self.family {
                ToolFamily::Qwen4Xml => parse_qwen4_xml_block(&rest, &self.tools)
                    .or_else(|| parse_json_call_envelope(&rest)),
                _ => parse_json_call_envelope(&rest)
                    .or_else(|| parse_qwen4_xml_block(&rest, &self.tools)),
            };
            if let Some((name, args)) = parsed {
                self.emit_parsed_call(name, args, &mut deltas);
                return (String::new(), deltas);
            }
            return (format!("<tool_call>{rest}"), deltas);
        }
        (rest, deltas)
    }
}
