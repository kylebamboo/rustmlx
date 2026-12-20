//! Output-item assembly for the Responses API: one state machine turns engine deltas into typed
//! output items (`reasoning` / `message` / `function_call`) and, when streaming, into the typed
//! SSE event sequence; the final response object is built from the same items in both modes.

use super::super::chat::json_quote;
use super::super::tools::{ParsedToolCall, ToolCallDelta};
use crate::json::Json;
use std::io::Write as _;
use std::net::TcpStream;

/// Token accounting for the `usage` object.
pub(super) struct Usage {
    pub input: usize,
    pub cached: usize,
    pub output: usize,
    pub reasoning: usize,
}

/// Static per-response fields echoed into every response object.
pub(super) struct RespMeta {
    id: String,
    created: u64,
    model: String,
    echo: String,
}

impl RespMeta {
    pub(super) fn new(
        root: &Json,
        chat_root: &Json,
        id: String,
        created: u64,
        model: &str,
        temperature: f32,
        top_p: f32,
    ) -> Self {
        let field = |k: &str, default: &str| -> String {
            root.get(k).filter(|v| !v.is_null()).map_or_else(|| default.to_string(), Json::to_json)
        };
        let num = |v: f32| if v.is_finite() { format!("{v}") } else { "null".to_string() };
        let tools = chat_root.get("tools").and_then(Json::as_array).map_or_else(
            || "[]".to_string(),
            |arr| {
                let flat: Vec<String> = arr
                    .iter()
                    .filter_map(|t| t.get("function"))
                    .map(|f| match f {
                        Json::Object(e) => {
                            let mut e = e.clone();
                            e.insert(0, ("type".into(), Json::String("function".into())));
                            Json::Object(e).to_json()
                        }
                        other => other.to_json(),
                    })
                    .collect();
                format!("[{}]", flat.join(","))
            },
        );
        let echo = format!(
            "\"instructions\":{},\"max_output_tokens\":{},\"metadata\":{},\"parallel_tool_calls\":{},\"previous_response_id\":null,\"reasoning\":{},\"store\":false,\"temperature\":{},\"text\":{},\"tool_choice\":{},\"tools\":{tools},\"top_p\":{},\"truncation\":\"disabled\"",
            field("instructions", "null"),
            field("max_output_tokens", "null"),
            field("metadata", "{}"),
            field("parallel_tool_calls", "true"),
            field("reasoning", "{\"effort\":null,\"summary\":null}"),
            num(temperature),
            field("text", "{\"format\":{\"type\":\"text\"}}"),
            field("tool_choice", "\"auto\""),
            num(top_p),
        );
        Self { id, created, model: model.to_string(), echo }
    }

    fn render(&self, status: &str, output: &[String], usage: Option<&Usage>, extra: &str) -> String {
        let usage = usage.map_or_else(
            || "null".to_string(),
            |u| {
                format!(
                    "{{\"input_tokens\":{},\"input_tokens_details\":{{\"cached_tokens\":{}}},\"output_tokens\":{},\"output_tokens_details\":{{\"reasoning_tokens\":{}}},\"total_tokens\":{}}}",
                    u.input,
                    u.cached,
                    u.output,
                    u.reasoning,
                    u.input + u.output
                )
            },
        );
        format!(
            "{{\"id\":{},\"object\":\"response\",\"created_at\":{},\"status\":{},\"model\":{},\"output\":[{}],\"usage\":{usage},{}{extra}}}",
            json_quote(&self.id),
            self.created,
            json_quote(status),
            json_quote(&self.model),
            output.join(","),
            self.echo,
        )
    }
}

#[derive(Copy, Clone, PartialEq, Eq)]
enum Kind {
    Reasoning,
    Message,
    FunctionCall,
}

struct Item {
    kind: Kind,
    id: String,
    /// Reasoning text, message text, or function-call arguments.
    text: String,
    call_id: String,
    name: String,
    tool_index: usize,
    done: bool,
}

impl Item {
    fn part_json(&self) -> String {
        match self.kind {
            Kind::Reasoning => format!("{{\"type\":\"reasoning_text\",\"text\":{}}}", json_quote(&self.text)),
            _ => format!(
                "{{\"type\":\"output_text\",\"text\":{},\"annotations\":[],\"logprobs\":[]}}",
                json_quote(&self.text)
            ),
        }
    }

    fn json(&self) -> String {
        let status = if self.done { "completed" } else { "in_progress" };
        let id = json_quote(&self.id);
        let parts = if self.done { self.part_json() } else { String::new() };
        match self.kind {
            Kind::Reasoning => format!(
                "{{\"id\":{id},\"type\":\"reasoning\",\"summary\":[],\"content\":[{parts}],\"status\":\"{status}\"}}"
            ),
            Kind::Message => format!(
                "{{\"id\":{id},\"type\":\"message\",\"status\":\"{status}\",\"role\":\"assistant\",\"content\":[{parts}]}}"
            ),
            Kind::FunctionCall => format!(
                "{{\"id\":{id},\"type\":\"function_call\",\"status\":\"{status}\",\"call_id\":{},\"name\":{},\"arguments\":{}}}",
                json_quote(&self.call_id),
                json_quote(&self.name),
                json_quote(&self.text)
            ),
        }
    }
}

/// Delta -> output-item state machine (+ typed SSE events when streaming).
pub(super) struct Assembler {
    meta: RespMeta,
    streaming: bool,
    seq: u64,
    events: Vec<(&'static str, String)>,
    items: Vec<Item>,
    open: Option<usize>,
    /// Whitespace-only text seen before any message item opened (dropped if a tool call follows).
    pending_ws: String,
}

impl Assembler {
    pub(super) fn new(meta: RespMeta, streaming: bool) -> Self {
        Self { meta, streaming, seq: 0, events: Vec::new(), items: Vec::new(), open: None, pending_ws: String::new() }
    }

    fn emit(&mut self, ty: &'static str, body: &str) {
        if !self.streaming {
            return;
        }
        let data = format!("{{\"type\":\"{ty}\",\"sequence_number\":{},{body}}}", self.seq);
        self.seq += 1;
        self.events.push((ty, data));
    }

    /// Write buffered SSE events (`event: <type>` + `data: <json>`).
    pub(super) fn flush_events(&mut self, stream: &mut TcpStream) -> std::io::Result<()> {
        if self.events.is_empty() {
            return Ok(());
        }
        let mut buf = String::new();
        for (ty, data) in self.events.drain(..) {
            buf.push_str("event: ");
            buf.push_str(ty);
            buf.push_str("\ndata: ");
            buf.push_str(&data);
            buf.push_str("\n\n");
        }
        stream.write_all(buf.as_bytes())?;
        stream.flush()
    }

    /// `response.created` + `response.in_progress`.
    pub(super) fn start(&mut self) {
        let r = self.meta.render("in_progress", &[], None, ",\"incomplete_details\":null,\"error\":null");
        self.emit("response.created", &format!("\"response\":{r}"));
        self.emit("response.in_progress", &format!("\"response\":{r}"));
    }

    fn open_item(&mut self, kind: Kind, call_id: String, name: String, tool_index: usize) -> usize {
        self.close_open();
        let idx = self.items.len();
        let prefix = match kind {
            Kind::Reasoning => "rs",
            Kind::Message => "msg",
            Kind::FunctionCall => "fc",
        };
        let id = format!("{prefix}_{}_{idx}", self.meta.id.trim_start_matches("resp_"));
        self.items.push(Item { kind, id, text: String::new(), call_id, name, tool_index, done: false });
        self.open = Some(idx);
        let item = &self.items[idx];
        let (item_json, item_id) = (item.json(), json_quote(&item.id));
        self.emit("response.output_item.added", &format!("\"output_index\":{idx},\"item\":{item_json}"));
        if kind != Kind::FunctionCall {
            let part = if kind == Kind::Reasoning {
                "{\"type\":\"reasoning_text\",\"text\":\"\"}"
            } else {
                "{\"type\":\"output_text\",\"text\":\"\",\"annotations\":[],\"logprobs\":[]}"
            };
            self.emit(
                "response.content_part.added",
                &format!("\"item_id\":{item_id},\"output_index\":{idx},\"content_index\":0,\"part\":{part}"),
            );
        }
        idx
    }

    fn close_open(&mut self) {
        let Some(idx) = self.open.take() else { return };
        let item = &mut self.items[idx];
        item.done = true;
        let item_id = json_quote(&item.id);
        let text_q = json_quote(&item.text);
        let (kind, part, item_json) = (item.kind, item.part_json(), item.json());
        let head = format!("\"item_id\":{item_id},\"output_index\":{idx}");
        match kind {
            Kind::Reasoning | Kind::Message => {
                let (ty, extra) = if kind == Kind::Reasoning {
                    ("response.reasoning_text.done", "")
                } else {
                    ("response.output_text.done", ",\"logprobs\":[]")
                };
                self.emit(ty, &format!("{head},\"content_index\":0,\"text\":{text_q}{extra}"));
                self.emit("response.content_part.done", &format!("{head},\"content_index\":0,\"part\":{part}"));
            }
            Kind::FunctionCall => {
                let name_q = json_quote(&self.items[idx].name);
                self.emit("response.function_call_arguments.done", &format!("{head},\"name\":{name_q},\"arguments\":{text_q}"));
            }
        }
        self.emit("response.output_item.done", &format!("\"output_index\":{idx},\"item\":{item_json}"));
    }

    fn append_text(&mut self, kind: Kind, delta: &str) {
        let idx = match self.open {
            Some(i) if self.items[i].kind == kind => i,
            _ => self.open_item(kind, String::new(), String::new(), 0),
        };
        self.items[idx].text.push_str(delta);
        let item_id = json_quote(&self.items[idx].id);
        let (ty, extra) = if kind == Kind::Reasoning {
            ("response.reasoning_text.delta", "")
        } else {
            ("response.output_text.delta", ",\"logprobs\":[]")
        };
        self.emit(
            ty,
            &format!("\"item_id\":{item_id},\"output_index\":{idx},\"content_index\":0,\"delta\":{}{extra}", json_quote(delta)),
        );
    }

    /// Feed one engine delta.
    pub(super) fn delta(&mut self, reasoning: &str, content: &str, tool_calls: Vec<ToolCallDelta>) {
        if !reasoning.is_empty() {
            self.append_text(Kind::Reasoning, reasoning);
        }
        if !content.is_empty() {
            let message_open = self.open.is_some_and(|i| self.items[i].kind == Kind::Message);
            if !message_open && content.trim().is_empty() {
                self.pending_ws.push_str(content);
            } else {
                let text = format!("{}{content}", std::mem::take(&mut self.pending_ws));
                self.append_text(Kind::Message, &text);
            }
        }
        for tc in tool_calls {
            self.pending_ws.clear();
            let found = self.items.iter().position(|it| it.kind == Kind::FunctionCall && it.tool_index == tc.index);
            let idx = match found {
                Some(i) => i,
                None => {
                    let call_id = tc.id.clone().unwrap_or_else(|| format!("call_{}_{}", self.meta.id, tc.index));
                    self.open_item(Kind::FunctionCall, call_id, tc.name.clone().unwrap_or_default(), tc.index)
                }
            };
            if tc.arguments_delta.is_empty() {
                continue;
            }
            self.items[idx].text.push_str(&tc.arguments_delta);
            let item_id = json_quote(&self.items[idx].id);
            self.emit(
                "response.function_call_arguments.delta",
                &format!("\"item_id\":{item_id},\"output_index\":{idx},\"delta\":{}", json_quote(&tc.arguments_delta)),
            );
        }
    }

    /// Concatenated reasoning text (for `reasoning_tokens`).
    pub(super) fn reasoning_text(&self) -> String {
        self.items.iter().filter(|i| i.kind == Kind::Reasoning).map(|i| i.text.as_str()).collect()
    }

    fn output_json(&self) -> Vec<String> {
        self.items.iter().map(Item::json).collect()
    }

    /// Close everything, emit `response.completed` / `response.incomplete`, return the response.
    pub(super) fn finish(&mut self, finish_reason: &str, calls: &[ParsedToolCall], usage: Usage) -> String {
        // The parser's completed calls are authoritative (same as the chat endpoint).
        let fc_positions: Vec<usize> =
            self.items.iter().enumerate().filter(|(_, it)| it.kind == Kind::FunctionCall).map(|(i, _)| i).collect();
        for (k, call) in calls.iter().enumerate() {
            let idx = match fc_positions.get(k) {
                Some(&i) => i,
                None => {
                    let i = self.open_item(Kind::FunctionCall, call.id.clone(), call.name.clone(), usize::MAX - k);
                    let item_id = json_quote(&self.items[i].id);
                    let args_q = json_quote(&call.arguments_json);
                    self.emit("response.function_call_arguments.delta", &format!("\"item_id\":{item_id},\"output_index\":{i},\"delta\":{args_q}"));
                    i
                }
            };
            let it = &mut self.items[idx];
            it.call_id.clone_from(&call.id);
            it.name.clone_from(&call.name);
            it.text.clone_from(&call.arguments_json);
        }
        if self.items.iter().all(|i| i.kind == Kind::Reasoning) {
            let ws = std::mem::take(&mut self.pending_ws);
            if ws.is_empty() {
                self.open_item(Kind::Message, String::new(), String::new(), 0);
            } else {
                self.append_text(Kind::Message, &ws);
            }
        }
        self.close_open();
        let (status, extra, event) = if finish_reason == "length" {
            ("incomplete", ",\"incomplete_details\":{\"reason\":\"max_output_tokens\"},\"error\":null", "response.incomplete")
        } else {
            ("completed", ",\"incomplete_details\":null,\"error\":null", "response.completed")
        };
        let body = self.meta.render(status, &self.output_json(), Some(&usage), extra);
        self.emit(event, &format!("\"response\":{body}"));
        body
    }

    /// Engine error mid-stream: close open items and emit `response.failed`.
    pub(super) fn fail(&mut self, message: &str) {
        self.close_open();
        let extra = format!(
            ",\"incomplete_details\":null,\"error\":{{\"code\":\"server_error\",\"message\":{}}}",
            json_quote(message)
        );
        let body = self.meta.render("failed", &self.output_json(), None, &extra);
        self.emit("response.failed", &format!("\"response\":{body}"));
    }
}
