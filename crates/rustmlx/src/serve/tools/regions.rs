//! Per-format tool-call region parsers used by [`super::ToolStreamParser`]: each turns the text
//! of one call region (after its open tag) into `(name, compact JSON arguments object)` pairs.

use super::format::{DS_SEP, GEMMA_QUOTE, KIMI_ARG_BEGIN};
use super::{ToolDef, serialize_json};
use crate::json::{self, Json};
use crate::serve::chat::json_quote;

/// One parsed call: `(name, compact JSON arguments object text)`.
pub(super) type Call = (String, String);

/// Byte length of the complete JSON object / array at the start of `s`, if it is complete.
pub(super) fn json_value_end(s: &str) -> Option<usize> {
    let b = s.as_bytes();
    if !matches!(b.first(), Some(b'{' | b'[')) {
        return None;
    }
    let (mut depth, mut in_str, mut esc) = (0usize, false, false);
    for (i, &c) in b.iter().enumerate() {
        if in_str {
            if esc {
                esc = false;
            } else if c == b'\\' {
                esc = true;
            } else if c == b'"' {
                in_str = false;
            }
            continue;
        }
        match c {
            b'"' => in_str = true,
            b'{' | b'[' => depth += 1,
            b'}' | b']' => {
                depth = depth.checked_sub(1)?;
                if depth == 0 {
                    return Some(i + 1);
                }
            }
            _ => {}
        }
    }
    None
}

/// Compact JSON text of `raw` when it is a JSON object.
pub(super) fn object_text(raw: &str) -> Option<String> {
    match json::parse(raw.trim()).ok()? {
        v @ Json::Object(_) => Some(serialize_json(&v)),
        _ => None,
    }
}

fn envelope_call(parsed: &Json) -> Option<Call> {
    let name = parsed.get("name")?.as_str()?.to_string();
    let args_val = parsed.get("arguments").or_else(|| parsed.get("parameters")).or_else(|| parsed.get("args"))?;
    let args_json = match args_val {
        Json::String(s) => s.clone(),
        other => serialize_json(other),
    };
    Some((name, args_json))
}

/// `{"name": .., "arguments"|"parameters"|"args": {..}}`.
pub(super) fn json_envelope(raw: &str) -> Option<Call> {
    envelope_call(&json::parse(raw.trim()).ok()?)
}

/// Mistral v3 `[{"name": .., "arguments": {..}}, ..]` (or a single envelope object).
pub(super) fn json_envelope_list(raw: &str) -> Option<Vec<Call>> {
    match json::parse(raw.trim()).ok()? {
        Json::Array(items) => items.iter().map(envelope_call).collect(),
        obj @ Json::Object(_) => Some(vec![envelope_call(&obj)?]),
        _ => None,
    }
}

/// The JSON types a property schema admits (`type` as a string or an array; a string `enum`
/// implies `string`). Empty when the schema does not say.
fn schema_types(schema: Option<&Json>) -> Vec<&str> {
    let Some(s) = schema else { return Vec::new() };
    match s.get("type") {
        Some(Json::String(t)) => vec![t.as_str()],
        Some(Json::Array(ts)) => ts.iter().filter_map(Json::as_str).collect(),
        _ => match s.get("enum") {
            Some(Json::Array(vals)) if vals.iter().all(|v| matches!(v, Json::String(_))) => vec!["string"],
            _ => Vec::new(),
        },
    }
}

/// `trimmed` as JSON text when it is a value of one of the non-string `types`.
fn typed_json(trimmed: &str, types: &[&str]) -> Option<String> {
    let v = json::parse(trimmed).ok()?;
    let ok = match &v {
        Json::Object(_) => types.contains(&"object"),
        Json::Array(_) => types.contains(&"array"),
        Json::Number(_) => types.iter().any(|t| matches!(*t, "number" | "integer")),
        Json::Bool(_) => types.contains(&"boolean"),
        Json::Null => types.contains(&"null"),
        Json::String(_) => false,
    };
    ok.then(|| serialize_json(&v))
}

/// How a tagged-argument format frames string values.
#[derive(Copy, Clone)]
pub(super) enum StringFraming {
    /// Qwen XML `<parameter=k>\nVALUE\n</parameter>`: one newline on each side is framing.
    NewlineWrapped,
    /// GLM / ATEM: the text between the tags is the value, byte for byte.
    Raw,
}

impl StringFraming {
    fn strip(self, raw: &str) -> &str {
        match self {
            Self::NewlineWrapped => {
                let v = raw.strip_prefix('\n').unwrap_or(raw);
                v.strip_suffix('\n').unwrap_or(v)
            }
            Self::Raw => raw,
        }
    }
}

/// Coerce a raw tagged parameter value to JSON text guided by its property schema: string
/// values keep their whitespace (minus the format's framing), other types are parsed as JSON.
fn coerce_param_value(raw_val: &str, param_schema: Option<&Json>, framing: StringFraming) -> String {
    let trimmed = raw_val.trim();
    let as_string = || json_quote(framing.strip(raw_val));
    let types = schema_types(param_schema);
    if types == ["string"] {
        return as_string();
    }
    if !types.is_empty() {
        if let Some(v) = typed_json(trimmed, &types) {
            return v;
        }
        if types.contains(&"boolean") && (trimmed.eq_ignore_ascii_case("true") || trimmed.eq_ignore_ascii_case("false")) {
            return trimmed.to_ascii_lowercase();
        }
        return as_string();
    }
    if matches!(trimmed, "true" | "false" | "null")
        || trimmed.parse::<i64>().is_ok()
        || ((trimmed.starts_with('{') || trimmed.starts_with('[')) && json::parse(trimmed).is_ok())
    {
        trimmed.to_string()
    } else {
        as_string()
    }
}

fn prop_schema<'a>(tools: &'a [ToolDef], fn_name: &str, key: &str) -> Option<&'a Json> {
    tools
        .iter()
        .find(|t| t.name == fn_name)
        .and_then(|td| td.parameters.get("properties"))
        .and_then(|pr| pr.get(key))
}

/// Repeated `open KEY mid [val_open] VALUE close` pairs (`<parameter=k>v</parameter>`,
/// `<arg_key>k</arg_key><arg_value>v</arg_value>`) as JSON object members, coerced per the
/// tool's schema.
fn xml_members(mut rest: &str, fn_name: &str, tools: &[ToolDef], tags: [&str; 4], framing: StringFraming) -> String {
    let [open, mid, val_open, close] = tags;
    let mut members = Vec::new();
    while let Some(p_open) = rest.find(open) {
        let after = &rest[p_open + open.len()..];
        let Some(p_mid) = after.find(mid) else { break };
        let key = after[..p_mid].trim();
        let mut val_region = &after[p_mid + mid.len()..];
        if !val_open.is_empty() {
            let Some(v) = val_region.trim_start().strip_prefix(val_open) else { break };
            val_region = v;
        }
        let Some(p_end) = val_region.find(close) else { break };
        let json_val = coerce_param_value(&val_region[..p_end], prop_schema(tools, fn_name, key), framing);
        members.push(format!("{}:{}", json_quote(key), json_val));
        rest = &val_region[p_end + close.len()..];
    }
    format!("{{{}}}", members.join(","))
}

/// Qwen4 `<function=fn>\n<parameter=k>\nv\n</parameter>\n</function>`.
pub(super) fn qwen4_xml(block: &str, tools: &[ToolDef]) -> Option<Call> {
    let fn_start = block.find("<function=")?;
    let after_fn = &block[fn_start + "<function=".len()..];
    let fn_close = after_fn.find('>')?;
    let fn_name = after_fn[..fn_close].trim().to_string();
    let body_end = after_fn.find("</function>").unwrap_or(after_fn.len());
    let body = &after_fn[fn_close + 1..body_end];
    let args = xml_members(body, &fn_name, tools, ["<parameter=", ">", "", "</parameter>"], StringFraming::NewlineWrapped);
    Some((fn_name, args))
}

/// GLM `fn<arg_key>k</arg_key><arg_value>v</arg_value>...`.
pub(super) fn glm_xml(block: &str, tools: &[ToolDef]) -> Option<Call> {
    let name_end = block.find("<arg_key>").unwrap_or(block.len());
    let name = block[..name_end].trim();
    // The reference parser only takes declared function names here.
    if !tools.iter().any(|t| t.name == name) {
        return None;
    }
    let args = xml_members(&block[name_end..], name, tools, ["<arg_key>", "</arg_key>", "<arg_value>", "</arg_value>"], StringFraming::Raw);
    Some((name.to_string(), args))
}

/// Muse ATEM `<atem:invoke name="fn">\n<atem:parameter name="k">v</atem:parameter>\n</atem:invoke>`
/// blocks (the text between `<atem:function_calls>` and `</atem:function_calls>`); string values
/// are verbatim.
pub(super) fn atem_calls(block: &str, tools: &[ToolDef]) -> Option<Vec<Call>> {
    const INVOKE: &str = "<atem:invoke name=\"";
    let mut calls = Vec::new();
    let mut rest = block;
    while let Some(p) = rest.find(INVOKE) {
        let after = &rest[p + INVOKE.len()..];
        let q = after.find("\">")?;
        let name = after[..q].trim();
        if name.is_empty() {
            return None;
        }
        let body = &after[q + 2..];
        let end = body.find("</atem:invoke>").unwrap_or(body.len());
        let tags = ["<atem:parameter name=\"", "\">", "", "</atem:parameter>"];
        calls.push((name.to_string(), xml_members(&body[..end], name, tools, tags, StringFraming::Raw)));
        rest = &body[end..];
    }
    (!calls.is_empty()).then_some(calls)
}

/// MiniCPM5 `name">` + `<param name="k">v</param>`... (the text after `<function name="`); a value may
/// be wrapped in `<![CDATA[...]]>`.
pub(super) fn minicpm_call(block: &str, tools: &[ToolDef]) -> Option<Call> {
    let q = block.find("\">")?;
    let name = block[..q].trim();
    if !tools.iter().any(|t| t.name == name) {
        return None;
    }
    let mut rest = &block[q + 2..];
    let mut members = Vec::new();
    while let Some(p) = rest.find("<param name=\"") {
        let after = &rest[p + "<param name=\"".len()..];
        let Some(k_end) = after.find("\">") else { break };
        let key = after[..k_end].trim();
        let mut val = &after[k_end + 2..];
        let mut text = String::new();
        // CDATA sections (a literal `]]>` is written as two of them); anything else is raw text
        while let Some(c) = val.strip_prefix("<![CDATA[") {
            let e = c.find("]]>")?;
            text.push_str(&c[..e]);
            val = &c[e + 3..];
        }
        if text.is_empty() && !after[k_end + 2..].starts_with("<![CDATA[") {
            let Some(e) = val.find("</param>") else { break };
            text.push_str(&val[..e]);
            val = &val[e..];
        }
        let Some(tail) = val.strip_prefix("</param>") else { break };
        members.push(format!("{}:{}", json_quote(key), coerce_param_value(&text, prop_schema(tools, name, key), StringFraming::Raw)));
        rest = tail;
    }
    Some((name.to_string(), format!("{{{}}}", members.join(","))))
}

/// The byte offset of the first `needle` outside `<![CDATA[...]]>` sections (a MiniCPM5 call may carry the
/// text `</function>` inside a value).
pub(super) fn find_outside_cdata(s: &str, needle: &str) -> Option<usize> {
    let mut i = 0;
    while i < s.len() {
        if s[i..].starts_with("<![CDATA[") {
            // an unfinished section: wait for more text
            i += s[i..].find("]]>")? + 3;
        } else if s[i..].starts_with(needle) {
            return Some(i);
        } else {
            i += s[i..].chars().next().map_or(1, char::len_utf8);
        }
    }
    None
}

/// One Gemma 4 value at `s` (after leading whitespace) as JSON text, plus the bytes consumed.
fn gemma_value(s: &str) -> Option<(String, usize)> {
    let lead = s.len() - s.trim_start().len();
    let t = &s[lead..];
    if let Some(body) = t.strip_prefix(GEMMA_QUOTE) {
        let end = body.find(GEMMA_QUOTE)?;
        return Some((json_quote(&body[..end]), lead + GEMMA_QUOTE.len() * 2 + end));
    }
    if let Some(mut rest) = t.strip_prefix('{') {
        let mut members = Vec::new();
        loop {
            rest = rest.trim_start();
            if let Some(r) = rest.strip_prefix('}') {
                return Some((format!("{{{}}}", members.join(",")), s.len() - r.len()));
            }
            if let Some(r) = rest.strip_prefix(',') {
                rest = r.trim_start();
            }
            let (key, r) = if let Some(q) = rest.strip_prefix(GEMMA_QUOTE) {
                let end = q.find(GEMMA_QUOTE)?;
                (&q[..end], &q[end + GEMMA_QUOTE.len()..])
            } else {
                let colon = rest.find(':')?;
                (rest[..colon].trim(), &rest[colon..])
            };
            let r = r.trim_start().strip_prefix(':')?;
            let (val, used) = gemma_value(r)?;
            members.push(format!("{}:{val}", json_quote(key)));
            rest = &r[used..];
        }
    }
    if let Some(mut rest) = t.strip_prefix('[') {
        let mut items = Vec::new();
        loop {
            rest = rest.trim_start();
            if let Some(r) = rest.strip_prefix(']') {
                return Some((format!("[{}]", items.join(",")), s.len() - r.len()));
            }
            if let Some(r) = rest.strip_prefix(',') {
                rest = r;
                continue;
            }
            let (val, used) = gemma_value(rest)?;
            items.push(val);
            rest = &rest[used..];
        }
    }
    let end = t.find([',', '}', ']']).unwrap_or(t.len());
    let tok = t[..end].trim();
    if tok.is_empty() {
        return None;
    }
    let val = if matches!(tok, "true" | "false" | "null") || json::parse(tok).is_ok_and(|v| matches!(v, Json::Number(_))) {
        tok.to_string()
    } else {
        json_quote(tok)
    };
    Some((val, lead + end))
}

/// Gemma 4 `call:fn{k:v,...}` (the text between `<|tool_call>` and `<tool_call|>`).
pub(super) fn gemma_call(block: &str) -> Option<Call> {
    let body = block.trim_start().strip_prefix("call:")?;
    let brace = body.find('{')?;
    let name = body[..brace].trim();
    if name.is_empty() {
        return None;
    }
    let (args, _) = gemma_value(&body[brace..])?;
    Some((name.to_string(), args))
}

/// The JSON object inside a DeepSeek argument region (optionally fenced in ```` ```json ````).
fn fenced_object(s: &str) -> Option<String> {
    let start = s.find('{')?;
    let end = json_value_end(&s[start..])?;
    object_text(&s[start..start + end])
}

/// DeepSeek `function<｜tool▁sep｜>fn\n```json\n{..}\n```` (R1 / V3) or `fn<｜tool▁sep｜>{..}`
/// (V3.1): the text between `<｜tool▁call▁begin｜>` and `<｜tool▁call▁end｜>`.
pub(super) fn deepseek_call(block: &str) -> Option<Call> {
    let sep = block.find(DS_SEP)?;
    let (head, tail) = (block[..sep].trim(), &block[sep + DS_SEP.len()..]);
    let tail_trim = tail.trim_start();
    if tail_trim.starts_with('{') || (head != "function" && !head.is_empty() && !tail_trim.contains('\n')) {
        return Some((head.to_string(), fenced_object(tail)?));
    }
    let nl = tail.find('\n').unwrap_or(tail.len());
    let name = tail[..nl].trim();
    if name.is_empty() {
        return None;
    }
    Some((name.to_string(), fenced_object(&tail[nl..])?))
}

/// Kimi `functions.NAME:IDX<|tool_call_argument_begin|>{..}`: the text between `<|tool_call_begin|>`
/// and `<|tool_call_end|>`. The id is `functions.` + the name + `:` + the call's index; a bare name
/// is accepted too.
pub(super) fn kimi_call(block: &str) -> Option<Call> {
    let (id, args) = block.split_once(KIMI_ARG_BEGIN)?;
    let id = id.trim();
    let id = id.strip_prefix("functions.").unwrap_or(id);
    let name = match id.rsplit_once(':') {
        Some((n, idx)) if !idx.is_empty() && idx.bytes().all(|b| b.is_ascii_digit()) => n,
        _ => id,
    };
    if name.is_empty() {
        return None;
    }
    Some((name.to_string(), fenced_object(args)?))
}

/// Outcome of scanning a Mistral `[TOOL_CALLS]` region.
pub(super) enum MistralStep {
    /// More text is needed.
    Need,
    /// The region is complete: bytes consumed and the calls it held.
    Done(usize, Vec<Call>),
    /// The region is not a tool call.
    Fail,
}

/// Mistral text after `[TOOL_CALLS]`: `fn[ARGS]{..}`, `fn[CALL_ID]id[ARGS]{..}`, `fn{..}` or a
/// v3 JSON array of envelopes.
pub(super) fn mistral_region(buf: &str) -> MistralStep {
    let lead = buf.len() - buf.trim_start().len();
    let t = &buf[lead..];
    if t.is_empty() {
        return MistralStep::Need;
    }
    if t.starts_with('[') && !t.starts_with("[ARGS]") && !t.starts_with("[CALL_ID]") {
        return match json_value_end(t) {
            None => MistralStep::Need,
            Some(end) => match json_envelope_list(&t[..end]) {
                Some(calls) => MistralStep::Done(lead + end, calls),
                None => MistralStep::Fail,
            },
        };
    }
    let (name_part, args_at) = if let Some(p) = t.find("[ARGS]") {
        (&t[..p], p + "[ARGS]".len())
    } else if let Some(p) = t.find('{') {
        if t[..p].contains('[') {
            return MistralStep::Need;
        }
        (&t[..p], p)
    } else {
        return if t.len() > 256 { MistralStep::Fail } else { MistralStep::Need };
    };
    let name = name_part.split("[CALL_ID]").next().unwrap_or("").trim();
    if name.is_empty() || !name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-' || c == '.') {
        return MistralStep::Fail;
    }
    let rest = &t[args_at..];
    let ws = rest.len() - rest.trim_start().len();
    let r = &rest[ws..];
    if r.is_empty() {
        return MistralStep::Need;
    }
    if !r.starts_with('{') {
        return MistralStep::Fail;
    }
    match json_value_end(r) {
        None => MistralStep::Need,
        Some(end) => match object_text(&r[..end]) {
            Some(args) => MistralStep::Done(lead + args_at + ws + end, vec![(name.to_string(), args)]),
            None => MistralStep::Fail,
        },
    }
}
