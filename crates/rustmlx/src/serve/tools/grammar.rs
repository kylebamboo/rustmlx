//! Strict / forced tool-call grammars per [`ToolFamily`] (`docs/FP_CONTRACT_GRAMMAR_MASK.md` §3).
//!
//! Forced `tool_choice` (`required` / named) masks from the answer start; otherwise strict tools
//! arm the grammar lazily on the family's call-open tag. With `parallel` the grammar admits one
//! or more calls, else exactly one (always exactly one for a named `tool_choice`).

use super::format::{
    ATEM_CLOSE, ATEM_OPEN, DS_CALL_BEGIN, DS_CALL_END, DS_CALLS_BEGIN, DS_CALLS_END, DS_SEP, GEMMA_CLOSE, GEMMA_OPEN,
    INKLING_INVOKE, KIMI_ARG_BEGIN, KIMI_CALL_BEGIN, KIMI_CALL_END, KIMI_CALLS_BEGIN, KIMI_CALLS_END,
};
use super::{ToolChoice, ToolDef, ToolFamily};
use crate::grammar::compose::{GNode, cached_compile_composed};
use crate::grammar::{
    Grammar, GrammarActivation, cached_compile_gbnf, cached_compile_json_schema, cached_wrap_schema_in_tags,
};
use crate::json::Json;
use crate::{Error, Result};

type Compiled = Result<Option<(Grammar, GrammarActivation)>>;

/// [`compile_tool_grammar_with`] using `family`'s default parallel-call setting.
pub fn compile_tool_grammar(tools: &[ToolDef], choice: &ToolChoice, family: ToolFamily) -> Compiled {
    compile_tool_grammar_with(tools, choice, family, family.default_parallel())
}

/// Compile the tool-call grammar + activation rule: from the answer start when `tool_choice` is
/// `Required` / `Named`, else lazily on the family's call-open tag. Schema errors fail the request
/// only when a tool is `strict` or the choice is forced. `parallel` admits more than one call per
/// turn.
pub fn compile_tool_grammar_with(
    tools: &[ToolDef],
    choice: &ToolChoice,
    family: ToolFamily,
    parallel: bool,
) -> Compiled {
    if tools.is_empty() || *choice == ToolChoice::None {
        return Ok(None);
    }
    let forced = matches!(choice, ToolChoice::Required | ToolChoice::Named(_));
    let strict = tools.iter().any(|t| t.strict);
    if forced || strict {
        return compile_family(tools, choice, family, parallel, forced);
    }
    // `auto` with plain tools: every call is still held to a declared name and its arguments,
    // armed lazily on the call-open tag. A schema this compiler does not support leaves the call
    // unconstrained rather than failing the request.
    let lazy = compile_family(tools, choice, family, parallel, false).ok().flatten();
    Ok(lazy.map(|(g, act)| match act {
        GrammarActivation::AfterAnswerTrigger(t) => (g, GrammarActivation::AfterTriggerToken(t)),
        other => (g, other),
    }))
}

fn compile_family(tools: &[ToolDef], choice: &ToolChoice, family: ToolFamily, parallel: bool, forced: bool) -> Compiled {
    let active: Vec<&ToolDef> = match choice {
        ToolChoice::Named(want) => tools.iter().filter(|t| &t.name == want).collect(),
        _ => tools.iter().collect(),
    };
    if active.is_empty() {
        return Ok(None);
    }
    // A named `tool_choice` asks for that one call; Llama's format carries one call per turn.
    let parallel = parallel && !family.single_call() && !matches!(choice, ToolChoice::Named(_));
    let act = |trigger: &str| {
        if forced {
            GrammarActivation::OnAnswerStart
        } else {
            GrammarActivation::AfterAnswerTrigger(trigger.into())
        }
    };
    match family {
        ToolFamily::Qwen4Xml => qwen4_grammar(&active, forced, parallel),
        ToolFamily::QwenJson | ToolFamily::Generic | ToolFamily::LlamaPythonTag => {
            json_envelope_grammar(&active, forced, parallel, family)
        }
        ToolFamily::Gemma4 => {
            let fns = gemma_fn_rules(&active)?;
            let call = format!("\"{GEMMA_OPEN}call:\" fns \"{GEMMA_CLOSE}\"");
            let root = match (forced, parallel) {
                (true, true) => format!("({call})+"),
                (true, false) => call,
                (false, true) => format!("\"call:\" fns \"{GEMMA_CLOSE}\" ({call})*"),
                (false, false) => format!("\"call:\" fns \"{GEMMA_CLOSE}\""),
            };
            let src = format!("root ::= {root}\n{fns}");
            Ok(Some((cached_compile_gbnf(&src)?, act(GEMMA_OPEN))))
        }
        ToolFamily::Glm => {
            // Whitespace may follow the open tag (a space, or one or two newlines).
            let fns = format!("{}glm-lead ::= (\" \" | \"\\n\" \"\\n\"? [ \\t]*)?\n", glm_fn_rules(&active)?);
            let call = "\"<tool_call>\" glm-lead fns \"</tool_call>\"";
            let root = match (forced, parallel) {
                (true, true) => format!("{call} (\"\\n\"? {call})*"),
                (true, false) => call.to_string(),
                (false, true) => format!("glm-lead fns \"</tool_call>\" (\"\\n\"? {call})*"),
                (false, false) => "glm-lead fns \"</tool_call>\"".to_string(),
            };
            let src = format!("root ::= {root}\n{fns}");
            Ok(Some((cached_compile_gbnf(&src)?, act("<tool_call>"))))
        }
        ToolFamily::DeepSeek => {
            let calls = GNode::Alt(
                active
                    .iter()
                    .flat_map(|t| {
                        // R1 / V3 `function<sep>fn` + fenced JSON, and V3.1 `fn<sep>{..}`.
                        [
                            GNode::seq(vec![
                                GNode::lit(&format!("{DS_CALL_BEGIN}function{DS_SEP}{}\n```json\n", t.name)),
                                GNode::Schema(t.parameters.clone()),
                                GNode::lit(&format!("\n```{DS_CALL_END}")),
                            ]),
                            GNode::seq(vec![
                                GNode::lit(&format!("{DS_CALL_BEGIN}{}{DS_SEP}", t.name)),
                                GNode::Schema(t.parameters.clone()),
                                GNode::lit(DS_CALL_END),
                            ]),
                        ]
                    })
                    .collect(),
            );
            let more = GNode::seq(vec![ws(), calls.clone()]);
            let body = GNode::seq(vec![
                ws(),
                GNode::one_or_more(calls, more, parallel),
                ws(),
                GNode::lit(DS_CALLS_END),
            ]);
            let node = if forced { GNode::seq(vec![GNode::lit(DS_CALLS_BEGIN), body]) } else { body };
            Ok(Some((cached_compile_composed(&node)?, act(DS_CALLS_BEGIN))))
        }
        ToolFamily::Kimi => {
            // `<|tool_call_begin|>functions.NAME:IDX<|tool_call_argument_begin|>{..}<|tool_call_end|>`
            let calls = GNode::Alt(
                active
                    .iter()
                    .map(|t| {
                        GNode::seq(vec![
                            GNode::lit(&format!("{KIMI_CALL_BEGIN}functions.{}:", t.name)),
                            GNode::Gbnf("root ::= [0-9]+".into()),
                            GNode::lit(KIMI_ARG_BEGIN),
                            GNode::Schema(t.parameters.clone()),
                            GNode::lit(KIMI_CALL_END),
                        ])
                    })
                    .collect(),
            );
            let more = GNode::seq(vec![ws(), calls.clone()]);
            let body = GNode::seq(vec![ws(), GNode::one_or_more(calls, more, parallel), ws(), GNode::lit(KIMI_CALLS_END)]);
            let node = if forced { GNode::seq(vec![GNode::lit(KIMI_CALLS_BEGIN), body]) } else { body };
            Ok(Some((cached_compile_composed(&node)?, act(KIMI_CALLS_BEGIN))))
        }
        ToolFamily::MiniCpm => {
            let mut rules = String::from("mc-val ::= ");
            rules.push_str(&not_containing("</param>"));
            rules.push('\n');
            let mut alts = Vec::new();
            for (ti, t) in active.iter().enumerate() {
                let names = property_names(t);
                let key = if names.is_empty() {
                    "[A-Za-z0-9_-]+".to_string()
                } else {
                    for k in &names {
                        check_ident("MiniCPM", k)?;
                    }
                    format!("({})", names.iter().map(|k| format!("\"{k}\"")).collect::<Vec<_>>().join(" | "))
                };
                rules.push_str(&format!("mcfn-{ti} ::= \"{}\\\">\" (\"<param name=\\\"\" {key} \"\\\">\" mc-val \"</param>\")* \"</function>\"\n", t.name));
                alts.push(format!("mcfn-{ti}"));
            }
            let fns = format!("fns ::= {}\n{rules}", alts.join(" | "));
            let open = "\"<function name=\\\"\"";
            let call = format!("{open} fns");
            let root = match (forced, parallel) {
                (true, true) => format!("{call} (\"\\n\"? {call})*"),
                (true, false) => call,
                (false, true) => format!("fns (\"\\n\"? {call})*"),
                (false, false) => "fns".to_string(),
            };
            Ok(Some((cached_compile_gbnf(&format!("root ::= {root}\n{fns}"))?, act(super::format::MINICPM_OPEN))))
        }
        ToolFamily::MuseAtem => {
            // One call per ` to=fn` message: with `parallel` the grammar starts over for the next message.
            let fns = atem_fn_rules(&active)?;
            let body = format!("\"\\n\"? fns \"{ATEM_CLOSE}\"");
            let root = if forced { format!("\"{ATEM_OPEN}\" {body}") } else { body };
            let g = cached_compile_gbnf(&format!("root ::= {root}\n{fns}"))?;
            Ok(Some((g.with_restart(parallel), act(ATEM_OPEN))))
        }
        ToolFamily::Harmony => Ok(Some(super::harmony::grammar(&active, forced)?)),
        ToolFamily::Inkling => {
            let env = |t: &&ToolDef| GNode::Schema(envelope_schema(&[*t], "args", false));
            let node = if forced {
                GNode::Alt(
                    active.iter().map(|t| GNode::seq(vec![GNode::lit(&format!("{}{INKLING_INVOKE}", t.name)), env(t)])).collect(),
                )
            } else {
                GNode::Schema(envelope_schema(&active, "args", false))
            };
            Ok(Some((cached_compile_composed(&node)?.with_restart(parallel), act(INKLING_INVOKE))))
        }
        ToolFamily::Mistral { args_tag: true } => {
            // `fn[ARGS]{..}` or `fn[CALL_ID]id[ARGS]{..}`.
            let call_id = GNode::opt(GNode::seq(vec![
                GNode::lit("[CALL_ID]"),
                GNode::Gbnf("root ::= [A-Za-z0-9]+".into()),
            ]));
            let tail = |t: &&ToolDef| {
                GNode::seq(vec![
                    GNode::lit(&t.name),
                    call_id.clone(),
                    GNode::lit("[ARGS]"),
                    GNode::Schema(t.parameters.clone()),
                ])
            };
            let first = GNode::Alt(active.iter().map(tail).collect());
            let full = GNode::Alt(
                active.iter().map(|t| GNode::seq(vec![GNode::lit("[TOOL_CALLS]"), tail(t)])).collect(),
            );
            let node = match (forced, parallel) {
                (true, true) => GNode::seq(vec![full.clone(), GNode::star(full)]),
                (true, false) => full,
                (false, true) => GNode::seq(vec![first, GNode::star(full)]),
                (false, false) => first,
            };
            Ok(Some((cached_compile_composed(&node)?, act("[TOOL_CALLS]"))))
        }
        ToolFamily::Mistral { args_tag: false } => {
            let env = GNode::Schema(envelope_schema(&active, "arguments", true));
            let sep = GNode::Alt(vec![GNode::lit(", "), GNode::lit(",")]);
            let more = GNode::seq(vec![sep, env.clone()]);
            // The v0.3 template writes `[TOOL_CALLS] [`: a space may precede the list. The template writes at most one space; at most a space and two newlines are admitted.
            let lead = GNode::opt(GNode::Gbnf(r#"root ::= " "? "\n"? "\n"?"#.into()));
            let list = GNode::seq(vec![lead, GNode::lit("["), GNode::one_or_more(env, more, parallel), GNode::lit("]")]);
            let node = if forced { GNode::seq(vec![GNode::lit("[TOOL_CALLS]"), list]) } else { list };
            Ok(Some((cached_compile_composed(&node)?, act("[TOOL_CALLS]"))))
        }
    }
}

/// `{"name": <const>, arg_key: <tool.parameters>}` for each tool, as an `anyOf` when several.
/// `with_id` adds the optional call `id` (string or number) Mistral Nemo and v0.3 write after `arguments`.
fn envelope_schema(active: &[&ToolDef], arg_key: &str, with_id: bool) -> Json {
    let mut branches: Vec<Json> = active
        .iter()
        .map(|t| {
            let mut props = vec![
                ("name".into(), Json::Object(vec![("const".into(), Json::String(t.name.clone()))])),
                (arg_key.into(), t.parameters.clone()),
            ];
            if with_id {
                let kind = |k: &str| Json::Object(vec![("type".into(), Json::String(k.into()))]);
                props.push(("id".into(), Json::Object(vec![("anyOf".into(), Json::Array(vec![kind("string"), kind("number")]))])));
            }
            Json::Object(vec![
                ("type".into(), Json::String("object".into())),
                ("properties".into(), Json::Object(props)),
                (
                    "required".into(),
                    Json::Array(vec![Json::String("name".into()), Json::String(arg_key.into())]),
                ),
                ("additionalProperties".into(), Json::Bool(false)),
            ])
        })
        .collect();
    if branches.len() == 1 {
        branches.swap_remove(0)
    } else {
        Json::Object(vec![("anyOf".into(), Json::Array(branches))])
    }
}

fn json_envelope_grammar(active: &[&ToolDef], forced: bool, parallel: bool, family: ToolFamily) -> Compiled {
    let llama = family == ToolFamily::LlamaPythonTag;
    let union_schema = envelope_schema(active, if llama { "parameters" } else { "arguments" }, false);
    if llama && !forced {
        let g = cached_compile_json_schema(&union_schema)?;
        return Ok(Some((g, GrammarActivation::AfterAnswerTrigger("<|python_tag|>".into()))));
    }
    if !forced {
        // After `<tool_call>`: `\n{..}\n</tool_call>`, then optionally more whole calls.
        let nl = || GNode::opt(GNode::lit("\n"));
        let tail = GNode::seq(vec![nl(), GNode::Schema(union_schema), nl(), GNode::lit("</tool_call>")]);
        let more = GNode::seq(vec![nl(), GNode::lit("<tool_call>"), tail.clone()]);
        let node = if parallel { GNode::seq(vec![tail, GNode::star(more)]) } else { tail };
        let g = cached_compile_composed(&node)?;
        return Ok(Some((g, GrammarActivation::AfterAnswerTrigger("<tool_call>".into()))));
    }
    let g = if llama {
        cached_wrap_schema_in_tags(&union_schema, "<|python_tag|>", "", true)?
    } else if !parallel {
        cached_wrap_schema_in_tags(&union_schema, "<tool_call>\n", "\n</tool_call>", false)?
    } else {
        let call = GNode::seq(vec![
            GNode::lit("<tool_call>\n"),
            GNode::Schema(union_schema),
            GNode::lit("\n</tool_call>"),
        ]);
        let more = GNode::seq(vec![GNode::lit("\n"), call.clone()]);
        cached_compile_composed(&GNode::one_or_more(call, more, true))?
    };
    Ok(Some((g, GrammarActivation::OnAnswerStart)))
}

/// Optional whitespace between call blocks.
fn ws() -> GNode {
    GNode::opt(GNode::Gbnf(r"root ::= [ \t\n]+".into()))
}

fn check_ident(kind: &str, k: &str) -> Result<()> {
    if k.is_empty() || !k.chars().all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-') {
        return Err(Error::InvalidArgument(format!(
            "{kind} tool property name {k:?} must contain only [A-Za-z0-9_-]"
        )));
    }
    Ok(())
}

fn property_names(t: &ToolDef) -> Vec<&str> {
    match t.parameters.get("properties") {
        Some(Json::Object(entries)) => entries.iter().map(|(k, _)| k.as_str()).collect(),
        _ => Vec::new(),
    }
}

/// Escape `s` as the body of a GBNF double-quoted literal.
fn gbnf_lit(s: &str) -> String {
    let mut out = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// GBNF for any text not containing `close` (an ASCII tag without class metacharacters).
fn not_containing(close: &str) -> String {
    let alts: Vec<String> = (0..close.len())
        .map(|i| {
            let prefix = &close[..i];
            let ch = &close[i..=i];
            if prefix.is_empty() { format!("[^{ch}]") } else { format!("{} [^{ch}]", gbnf_lit(prefix)) }
        })
        .collect();
    format!("({})*", alts.join(" | "))
}

fn qwen4_grammar(active: &[&ToolDef], forced: bool, parallel: bool) -> Compiled {
    let mut fn_alts = Vec::with_capacity(active.len());
    let mut rules = vec![format!("q4-val ::= {}", not_containing("</parameter>"))];
    for (ti, t) in active.iter().enumerate() {
        let mut params = Vec::new();
        for k in property_names(t) {
            check_ident("Qwen4 XML", k)?;
            params.push(format!("\"<parameter={k}>\\n\" q4-val \"\\n</parameter>\\n\""));
        }
        let body = if params.is_empty() { "\"\"".to_string() } else { format!("({})*", params.join(" | ")) };
        rules.push(format!("q4fn-{ti} ::= \"<function={}>\\n\" {body} \"</function>\\n\"", t.name));
        fn_alts.push(format!("q4fn-{ti}"));
    }
    let fns = fn_alts.join(" | ");
    let call = format!("\"<tool_call>\\n\" ({fns}) \"</tool_call>\"");
    // Whitespace may follow the last call.
    let more = if parallel { format!(" (\"\\n\"? {call})* [ \\t\\n]*") } else { " [ \\t\\n]*".to_string() };
    let (root, act) = if forced {
        (format!("{call}{more}"), GrammarActivation::OnAnswerStart)
    } else {
        (
            format!("\"\\n\"? ({fns}) \"</tool_call>\"{more}"),
            GrammarActivation::AfterAnswerTrigger("<tool_call>".into()),
        )
    };
    let src = format!("root ::= {root}\n{}\n", rules.join("\n"));
    Ok(Some((cached_compile_gbnf(&src)?, act)))
}

/// Shared Gemma 4 value rules (`<|"|>`-quoted strings, bare keys).
const GEMMA_VALUE_RULES: &str = r#"gstr ::= "<|\"|>" ([^<] | "<" [^|] | "<|" [^"] | "<|\"" [^|] | "<|\"|" [^>])* "<|\"|>"
gint ::= "-"? [0-9]+
gnum ::= "-"? [0-9]+ ("." [0-9]+)? ([eE] [-+]? [0-9]+)?
gbool ::= "true" | "false"
gval ::= gstr | gnum | gbool | "null" | gobj | garr
gobj ::= "{" (gkey ":" gval ("," gkey ":" gval)*)? "}"
gkey ::= [A-Za-z0-9_-]+
garr ::= "[" (gval ("," gval)*)? "]"
"#;

/// The Gemma value rule for one property schema (typed where the schema says so).
fn gemma_prop_rule(schema: Option<&Json>) -> String {
    if let Some(Json::Array(vals)) = schema.and_then(|s| s.get("enum")) {
        let alts: Vec<String> = vals
            .iter()
            .filter_map(|v| match v {
                Json::String(s) => Some(format!("\"<|\\\"|>\" {} \"<|\\\"|>\"", gbnf_lit(s))),
                Json::Null => None,
                other => Some(gbnf_lit(&super::serialize_json(other))),
            })
            .collect();
        if !alts.is_empty() {
            return format!("({})", alts.join(" | "));
        }
    }
    match schema.and_then(|s| s.get("type")).and_then(Json::as_str) {
        Some("string") => "gstr",
        Some("integer") => "gint",
        Some("number") => "gnum",
        Some("boolean") => "gbool",
        Some("array") => "garr",
        Some("object") => "gobj",
        _ => "gval",
    }
    .to_string()
}

fn gemma_fn_rules(active: &[&ToolDef]) -> Result<String> {
    let mut rules = String::new();
    let mut alts = Vec::new();
    for (ti, t) in active.iter().enumerate() {
        let props = t.parameters.get("properties");
        let names = property_names(t);
        let kv = if names.is_empty() {
            "gkey \":\" gval".to_string()
        } else {
            let mut kv_alts = Vec::new();
            for k in names {
                check_ident("Gemma 4", k)?;
                kv_alts.push(format!("\"{k}:\" {}", gemma_prop_rule(props.and_then(|p| p.get(k)))));
            }
            format!("({})", kv_alts.join(" | "))
        };
        rules.push_str(&format!("gkv-{ti} ::= {kv}\ngfn-{ti} ::= \"{}{{\" (gkv-{ti} (\",\" gkv-{ti})*)? \"}}\"\n", t.name));
        alts.push(format!("gfn-{ti}"));
    }
    Ok(format!("fns ::= {}\n{rules}{GEMMA_VALUE_RULES}", alts.join(" | ")))
}

fn atem_fn_rules(active: &[&ToolDef]) -> Result<String> {
    let mut rules = format!("atem-val ::= {}\n", not_containing("</atem:parameter>"));
    let mut alts = Vec::new();
    for (ti, t) in active.iter().enumerate() {
        let names = property_names(t);
        let key = if names.is_empty() {
            "[A-Za-z0-9_-]+".to_string()
        } else {
            for k in &names {
                check_ident("ATEM", k)?;
            }
            format!("({})", names.iter().map(|k| format!("\"{k}\"")).collect::<Vec<_>>().join(" | "))
        };
        rules.push_str(&format!(
            "atemfn-{ti} ::= \"<atem:invoke name=\\\"{}\\\">\" \"\\n\"? (\"<atem:parameter name=\\\"\" {key} \"\\\">\" atem-val \"</atem:parameter>\" \"\\n\"?)* \"</atem:invoke>\" \"\\n\"?\n",
            t.name
        ));
        alts.push(format!("atemfn-{ti}"));
    }
    Ok(format!("fns ::= {}\n{rules}", alts.join(" | ")))
}

fn glm_fn_rules(active: &[&ToolDef]) -> Result<String> {
    let mut rules = format!("glm-val ::= {}\n", not_containing("</arg_value>"));
    let mut alts = Vec::new();
    for (ti, t) in active.iter().enumerate() {
        let names = property_names(t);
        let key = if names.is_empty() {
            "[A-Za-z0-9_-]+".to_string()
        } else {
            for k in &names {
                check_ident("GLM", k)?;
            }
            format!("({})", names.iter().map(|k| format!("\"{k}\"")).collect::<Vec<_>>().join(" | "))
        };
        rules.push_str(&format!(
            "glmfn-{ti} ::= \"{}\" \"\\n\"? (\"<arg_key>\" {key} \"</arg_key>\" \"\\n\"? \"<arg_value>\" glm-val \"</arg_value>\" \"\\n\"?)*\n",
            t.name
        ));
        alts.push(format!("glmfn-{ti}"));
    }
    Ok(format!("fns ::= {}\n{rules}", alts.join(" | ")))
}
