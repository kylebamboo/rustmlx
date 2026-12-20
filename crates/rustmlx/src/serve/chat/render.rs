//! Jinja2 chat-template rendering, `ThoughtProtocol` detection, and exact Radix KV prefix-boundary
//! calculation for `rustmlx serve` and `rustmlx generate`.

use super::canonicalize::{
    anthropic_to_openai_messages, canonicalize_messages, synth_json_messages, tools_to_jinja_value,
};
use super::{BRACKET_CLOSE, BRACKET_OPEN, ChatMessage, EncodedChat, ThoughtProtocol, encode_chat_messages_with};
use crate::json::{self, Json};
use crate::serve::tools::{
    ToolChoice, ToolDef, ToolFamily, apply_tools_to_messages, merge_system_block, template_mentions_tools,
    tool_system_block,
};
use crate::tokenizer::Tokenizer;
use crate::tokenizer::jinja::{ChatTemplate, Value, presets};
use crate::{Error, Result};
use std::collections::{HashMap, VecDeque};
use std::sync::{Mutex, OnceLock};

const RENDER_TOK_CACHE_CAP: usize = 32;
type RenderTokKey = (u64, [u8; 32], usize);
type RenderTokCache = Mutex<VecDeque<(RenderTokKey, Vec<u32>)>>;

fn encode_rendered_cached(tok: &Tokenizer, rendered: &str) -> Result<Vec<u32>> {
    static CACHE: OnceLock<RenderTokCache> = OnceLock::new();
    let key: RenderTokKey = (
        tok.instance_id(),
        crate::sha256::sha256(rendered.as_bytes()),
        rendered.len(),
    );
    let cache = CACHE.get_or_init(|| Mutex::new(VecDeque::with_capacity(RENDER_TOK_CACHE_CAP)));
    if let Ok(mut g) = cache.lock()
        && let Some(pos) = g.iter().position(|(k, _)| *k == key)
        && let Some((k, toks)) = g.remove(pos)
    {
        let out = toks.clone();
        g.push_back((k, toks));
        return Ok(out);
    }
    let toks = tok.encode_rendered_chat(&crate::vision::expand_media_marker(tok, rendered))?;
    if let Ok(mut g) = cache.lock() {
        if g.len() >= RENDER_TOK_CACHE_CAP {
            g.pop_front();
        }
        g.push_back((key, toks.clone()));
    }
    Ok(toks)
}

/// Pre-parsed server-level Jinja2 configuration shared across all HTTP worker threads.
#[derive(Clone, Debug)]
pub struct ChatRenderConfig {
    pub use_jinja: bool,
    pub default_template: Option<ChatTemplate>,
    pub tool_use_template: Option<ChatTemplate>,
    pub default_kwargs: Vec<(String, Json)>,
    pub is_qwen4: bool,
    /// Whether `default_template` reads a `tools` variable; when it does not, active tools are
    /// declared through a polyfilled system prompt instead.
    pub default_tools_aware: bool,
    /// Whether `default_template` reads `reasoning_effort` (the Muse Glimmer 1.5 template, which
    /// accepts only `low` / `medium` / `high` / `xhigh`): the request's controls are mapped onto those.
    pub default_reads_effort: bool,
    /// Whether `default_template` is Mistral Small 4's (`reasoning_effort` is `none` or `high` only):
    /// the request's effort word is mapped onto those.
    pub default_small4_effort: bool,
    /// Whether `default_template` is the gpt-oss Harmony template: `reasoning_effort` is mapped
    /// onto `low` / `medium` / `high` and assistant reasoning moves to the `thinking` field.
    pub default_harmony: bool,
    /// Whether `default_template` is a Nemotron-H one: `reasoning_effort` and a request that
    /// switched thinking off set its `enable_thinking` / `low_effort` / `medium_effort` flags.
    pub default_nemotron: bool,
}

impl ChatRenderConfig {
    /// Resolve and pre-compile the active Jinja2 template(s) and `--chat-template-kwargs` at
    /// server startup so syntax errors fail fast and HTTP requests skip re-parsing.
    pub fn build(
        tok: &Tokenizer,
        is_qwen4: bool,
        use_jinja: bool,
        template_override: Option<&str>,
        kwargs_json: Option<&str>,
    ) -> Result<Self> {
        let mut default_kwargs = Vec::new();
        if let Some(raw_kw) = kwargs_json.map(str::trim).filter(|s| !s.is_empty()) {
            let parsed = json::parse(raw_kw).map_err(|e| {
                Error::InvalidArgument(format!("invalid --chat-template-kwargs JSON: {e}"))
            })?;
            let Json::Object(entries) = parsed else {
                return Err(Error::InvalidArgument(
                    "--chat-template-kwargs must be a JSON object".into(),
                ));
            };
            for (k, v) in entries {
                default_kwargs.push((k, v));
            }
        }

        if !use_jinja {
            return Ok(Self {
                use_jinja: false,
                default_template: None,
                tool_use_template: None,
                default_kwargs,
                is_qwen4,
                default_tools_aware: false,
                default_reads_effort: false,
                default_small4_effort: false,
                default_harmony: false,
                default_nemotron: false,
            });
        }

        let compile_src = |raw: &str| -> Result<(ChatTemplate, bool, bool, bool, bool, bool)> {
            let src = if presets::is_jinja_source(raw) {
                raw
            } else {
                presets::resolve_preset(raw).ok_or_else(|| {
                    Error::InvalidArgument(format!(
                        "unknown chat template preset {raw:?} (expected Jinja source or preset: {})",
                        presets::preset_names()
                    ))
                })?
            };
            let harmony = src.contains("<|channel|>analysis<|message|>") && src.contains("message.thinking");
            Ok((ChatTemplate::parse(src)?, template_mentions_tools(src), src.contains("reasoning_effort_map"), super::mistral_effort::is_small4_template(src), harmony, super::nemotron_effort::is_nemotron_template(src)))
        };

        if let Some(ov) = template_override.map(str::trim).filter(|s| !s.is_empty()) {
            let (compiled, aware, effort, small4, harmony, nemotron) = compile_src(ov)?;
            return Ok(Self {
                use_jinja: true,
                default_template: Some(compiled),
                tool_use_template: None,
                default_kwargs,
                is_qwen4,
                default_tools_aware: aware,
                default_reads_effort: effort,
                default_small4_effort: small4,
                default_harmony: harmony,
                default_nemotron: nemotron,
            });
        }

        let (default_template, default_tools_aware, default_reads_effort, default_small4_effort, default_harmony, default_nemotron) = match tok.chat_template() {
            Some(raw) => {
                let (t, aware, effort, small4, harmony, nemotron) = compile_src(raw)?;
                (Some(t), aware, effort, small4, harmony, nemotron)
            }
            None => (None, false, false, false, false, false),
        };
        let tool_use_template = match tok.chat_template_variant("tool_use") {
            Some(raw) => compile_src(raw).ok().map(|(t, ..)| t),
            None => None,
        };

        Ok(Self {
            use_jinja: true,
            default_template,
            tool_use_template,
            default_kwargs,
            is_qwen4,
            default_tools_aware,
            default_reads_effort,
            default_small4_effort,
            default_harmony,
            default_nemotron,
        })
    }

    /// Whether active tools must be declared in a polyfilled system prompt: the template chosen
    /// for tool requests never reads `tools`.
    fn needs_tool_polyfill(&self) -> bool {
        self.tool_use_template.is_none() && !self.default_tools_aware
    }

    /// Whether Jinja2 rendering is active for this server + tokenizer.
    pub fn has_active_jinja(&self) -> bool {
        self.use_jinja && (self.default_template.is_some() || self.tool_use_template.is_some())
    }

    /// Encode an OpenAI / Ollama chat request, using the compiled Jinja2 template when active
    /// (bypassing `tools::apply_tools_to_messages` and pre-deserializing `tool_calls[].function.arguments`),
    /// or falling back to `encode_chat_messages` when `--no-jinja` is set or no template metadata exists.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_openai_request(
        &self,
        tok: &Tokenizer,
        root: &Json,
        raw_messages: &[ChatMessage],
        tool_defs: &[ToolDef],
        tool_choice: &ToolChoice,
        family: ToolFamily,
        disable_thinking: bool,
    ) -> Result<EncodedChat> {
        let mut enc = self.encode_openai_inner(tok, root, raw_messages, tool_defs, tool_choice, family, disable_thinking)?;
        enc.history_calls = super::history_call_count(root);
        Ok(enc)
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_openai_inner(&self, tok: &Tokenizer, root: &Json, raw_messages: &[ChatMessage], tool_defs: &[ToolDef], tool_choice: &ToolChoice, family: ToolFamily, disable_thinking: bool) -> Result<EncodedChat> {
        let active_tools = !tool_defs.is_empty() && *tool_choice != ToolChoice::None;
        let chosen_tmpl = if active_tools {
            self.tool_use_template
                .as_ref()
                .or(self.default_template.as_ref())
        } else {
            self.default_template.as_ref()
        };

        let Some(tmpl) = chosen_tmpl.filter(|_| self.use_jinja) else {
            let mutated = apply_tools_to_messages(
                raw_messages,
                root.get("messages"),
                if active_tools { tool_defs } else { &[] },
                tool_choice,
                family,
            );
            return encode_chat_messages_with(tok, &mutated, self.is_qwen4, disable_thinking, effort_word(root));
        };

        let raw_json_msgs = match root.get("messages").and_then(Json::as_array) {
            Some(arr) => arr.to_vec(),
            None => synth_json_messages(raw_messages),
        };
        if active_tools && self.needs_tool_polyfill() {
            let (json_msgs, flat) = polyfill_tools(
                &raw_json_msgs,
                raw_messages,
                root.get("messages"),
                tool_defs,
                tool_choice,
                family,
            );
            return self.render_and_encode(tok, tmpl, &json_msgs, &flat, None, Some(root), disable_thinking);
        }
        let tools_val = if active_tools {
            Some(tools_to_jinja_value(root.get("tools"), tool_defs))
        } else {
            None
        };
        self.render_and_encode(
            tok,
            tmpl,
            &raw_json_msgs,
            raw_messages,
            tools_val,
            Some(root),
            disable_thinking,
        )
    }

    /// Encode an Anthropic `/v1/messages` request via Jinja2 when active, or via the built-in
    /// formatter otherwise. `history_calls` is the number of tool calls the history holds, as the parser
    /// numbered them (`parse_anthropic_messages`).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_anthropic_request(
        &self,
        tok: &Tokenizer,
        root: &Json,
        parsed_msgs: &[ChatMessage],
        extras: &Json,
        tool_defs: &[ToolDef],
        tool_choice: &ToolChoice,
        family: ToolFamily,
        disable_thinking: bool,
        history_calls: usize,
    ) -> Result<EncodedChat> {
        let mut enc = self.encode_anthropic_inner(tok, root, parsed_msgs, extras, tool_defs, tool_choice, family, disable_thinking)?;
        enc.history_calls = history_calls;
        Ok(enc)
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_anthropic_inner(&self, tok: &Tokenizer, root: &Json, parsed_msgs: &[ChatMessage], extras: &Json, tool_defs: &[ToolDef], tool_choice: &ToolChoice, family: ToolFamily, disable_thinking: bool) -> Result<EncodedChat> {
        let active_tools = !tool_defs.is_empty() && *tool_choice != ToolChoice::None;
        let chosen_tmpl = if active_tools {
            self.tool_use_template
                .as_ref()
                .or(self.default_template.as_ref())
        } else {
            self.default_template.as_ref()
        };

        let Some(tmpl) = chosen_tmpl.filter(|_| self.use_jinja) else {
            let with_tools = apply_tools_to_messages(
                parsed_msgs,
                Some(extras),
                if active_tools { tool_defs } else { &[] },
                tool_choice,
                family,
            );
            return encode_chat_messages_with(tok, &with_tools, self.is_qwen4, disable_thinking, effort_word(root));
        };

        let (json_msgs, flat_msgs) = anthropic_to_openai_messages(root)?;
        if active_tools && self.needs_tool_polyfill() {
            let (json_msgs, flat) = if family == ToolFamily::DeepSeek {
                polyfill_tools(&json_msgs, &flat_msgs, None, tool_defs, tool_choice, family)
            } else {
                polyfill_tools(&[], parsed_msgs, Some(extras), tool_defs, tool_choice, family)
            };
            return self.render_and_encode(tok, tmpl, &json_msgs, &flat, None, Some(root), disable_thinking);
        }
        let tools_val = if active_tools {
            Some(tools_to_jinja_value(None, tool_defs))
        } else {
            None
        };
        self.render_and_encode(
            tok,
            tmpl,
            &json_msgs,
            &flat_msgs,
            tools_val,
            Some(root),
            disable_thinking,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn render_and_encode(
        &self,
        tok: &Tokenizer,
        tmpl: &ChatTemplate,
        raw_json_msgs: &[Json],
        flat_msgs: &[ChatMessage],
        tools_val: Option<Value>,
        req_root: Option<&Json>,
        disable_thinking: bool,
    ) -> Result<EncodedChat> {
        // the Harmony conventions belong to the Harmony template itself, not to a per-tool-use variant
        let harmony = self.default_harmony && self.default_template.as_ref().is_some_and(|d| std::ptr::eq(d, tmpl));
        let nemotron = self.default_nemotron && self.default_template.as_ref().is_some_and(|d| std::ptr::eq(d, tmpl));
        let canon = |parse_args: bool| {
            let (mut msgs, had_strings) = canonicalize_messages(raw_json_msgs, parse_args);
            if harmony {
                super::harmony_effort::fix_messages(&mut msgs);
            }
            (msgs, had_strings)
        };
        let (canon_parsed, had_arg_strings) = canon(true);
        let base_ctx = self.build_base_context(tok, tools_val, req_root, disable_thinking, harmony, nemotron)?;

        let (mut rendered, used_parse_args) =
            match render_with_msgs(tmpl, &base_ctx, &canon_parsed, true) {
                Ok(s) => (s, true),
                Err(first_err) if had_arg_strings => {
                    let (canon_raw, _) = canon(false);
                    match render_with_msgs(tmpl, &base_ctx, &canon_raw, true) {
                        Ok(s) => (s, false),
                        Err(_) => return Err(first_err),
                    }
                }
                Err(e) => return Err(e),
            };
        let req_explicit_rs = req_root
            .and_then(|r| r.get("chat_template_kwargs"))
            .and_then(|k| k.get("reasoning_strength"))
            .and_then(Json::as_str)
            .is_some_and(|s| !s.eq_ignore_ascii_case("none") && !s.eq_ignore_ascii_case("off"));
        if disable_thinking
            && !req_explicit_rs
            && tok.token_to_id("<|start|>").is_some()
            && tok.token_to_id("<|message|>").is_some()
            && tok.token_to_id("<|eot|>").is_some()
            && rendered.ends_with("<|start|>assistant")
        {
            rendered.push_str(" to=user<|message|>");
        }

        let tokens = encode_rendered_cached(tok, &rendered)?;
        if tokens.is_empty() {
            return Err(Error::InvalidArgument(
                "rendered Jinja chat prompt encoded to 0 tokens".into(),
            ));
        }

        let canon_for_prefixes = if used_parse_args {
            canon_parsed
        } else {
            canon(false).0
        };

        let leading_sys = flat_msgs
            .iter()
            .take_while(|m| m.role == "system" || m.role == "developer")
            .count();
        let mut system_prefix_len = 0usize;
        if leading_sys > 0 && leading_sys < canon_for_prefixes.len() {
            if let Ok(sys_str) =
                render_with_msgs(tmpl, &base_ctx, &canon_for_prefixes[..leading_sys], false)
                && !sys_str.is_empty()
                && let Ok(sys_toks) = encode_rendered_cached(tok, &sys_str)
            {
                system_prefix_len = token_lcp(&tokens, &sys_toks);
            }
        } else if leading_sys == 0
            && let Ok(empty_str) = render_with_msgs(tmpl, &base_ctx, &[], false)
            && !empty_str.is_empty()
            && let Ok(empty_toks) = encode_rendered_cached(tok, &empty_str)
        {
            system_prefix_len = token_lcp(&tokens, &empty_toks);
        }
        if system_prefix_len >= tokens.len() {
            system_prefix_len = 0;
        }

        let mut cache_control_prefix_len = None;
        if let Some((cc_idx, bp)) = flat_msgs
            .iter()
            .enumerate()
            .rev()
            .find_map(|(i, m)| m.cache_prefix_bytes.map(|b| (i, b)))
            && cc_idx < canon_for_prefixes.len()
        {
            let mut sub = canon_for_prefixes[..=cc_idx].to_vec();
            let full_content = &flat_msgs[cc_idx].content;
            if bp > 0 && bp < full_content.len() && full_content.is_char_boundary(bp) {
                sub[cc_idx] = replace_msg_content(&sub[cc_idx], &full_content[..bp]);
            }
            if let Ok(cc_str) = render_with_msgs(tmpl, &base_ctx, &sub, false)
                && !cc_str.is_empty()
                && let Ok(cc_toks) = encode_rendered_cached(tok, &cc_str)
            {
                let lcp = token_lcp(&tokens, &cc_toks);
                if lcp > 0 && lcp < tokens.len() {
                    cache_control_prefix_len = Some(lcp);
                }
            }
        }

        let protocol = detect_rendered_protocol(tok, &rendered, disable_thinking, tmpl.mentions_bracket_think());
        Ok(EncodedChat {
            tokens,
            protocol,
            system_prefix_len,
            cache_control_prefix_len,
            history_calls: 0,
        })
    }

    fn build_base_context(
        &self,
        tok: &Tokenizer,
        tools_val: Option<Value>,
        req_root: Option<&Json>,
        disable_thinking: bool,
        harmony: bool,
        nemotron: bool,
    ) -> Result<HashMap<String, Value>> {
        let mut ctx = HashMap::new();
        let meta = tok.chat_meta();
        ctx.insert(
            "bos_token".into(),
            Value::Str(meta.bos_token.clone().unwrap_or_default()),
        );
        ctx.insert(
            "eos_token".into(),
            Value::Str(meta.eos_token.clone().unwrap_or_default()),
        );
        if let Some(ref u) = meta.unk_token {
            ctx.insert("unk_token".into(), Value::Str(u.clone()));
        }
        if let Some(ref s) = meta.sep_token {
            ctx.insert("sep_token".into(), Value::Str(s.clone()));
        }
        if let Some(ref p) = meta.pad_token {
            ctx.insert("pad_token".into(), Value::Str(p.clone()));
        }
        ctx.insert("tools".into(), tools_val.unwrap_or(Value::None));

        for (k, v) in &self.default_kwargs {
            ctx.insert(k.clone(), Value::from_json(v));
        }

        if let Some(root) = req_root {
            if let Some(rf) = root.get("response_format").filter(|v| !v.is_null()) {
                ctx.insert("response_format".into(), Value::from_json(rf));
            }
            if let Some(b) = root.get("enable_thinking").and_then(Json::as_bool) {
                ctx.insert("enable_thinking".into(), Value::Bool(b));
            }
            if let Some(eff) = root.get("reasoning_effort").and_then(Json::as_str) {
                let mapped = if self.is_qwen4 && eff.eq_ignore_ascii_case("none") {
                    "off".to_string()
                } else {
                    eff.to_string()
                };
                ctx.insert("reasoning_effort".into(), Value::Str(mapped));
            }
            if let Some(kw_val) = root.get("chat_template_kwargs").filter(|v| !v.is_null()) {
                let Json::Object(entries) = kw_val else {
                    return Err(Error::InvalidArgument(
                        "\"chat_template_kwargs\" must be a JSON object".into(),
                    ));
                };
                for (k, v) in entries {
                    if self.is_qwen4
                        && k == "reasoning_effort"
                        && v.as_str().is_some_and(|s| s.eq_ignore_ascii_case("none"))
                    {
                        ctx.insert(k.clone(), Value::Str("off".into()));
                    } else {
                        ctx.insert(k.clone(), Value::from_json(v));
                    }
                }
            }
        }

        let req_has_rs = req_root
            .and_then(|r| r.get("chat_template_kwargs"))
            .and_then(|k| k.get("reasoning_strength"))
            .is_some();
        let is_muse_atem = tok.token_to_id("<|start|>").is_some()
            && tok.token_to_id("<|message|>").is_some()
            && tok.token_to_id("<|eot|>").is_some();
        if is_muse_atem && !req_has_rs {
            if disable_thinking {
                ctx.insert("reasoning_strength".into(), Value::Str("none".into()));
            } else if let Some(eff) = req_root.and_then(|r| r.get("reasoning_effort")).and_then(Json::as_str) {
                ctx.insert("reasoning_strength".into(), Value::Str(eff.to_string()));
            }
        }
        if is_muse_atem && self.default_reads_effort {
            super::muse_effort::normalize(&mut ctx, disable_thinking);
        }
        if self.default_small4_effort {
            super::mistral_effort::normalize(&mut ctx);
        }
        if harmony {
            super::harmony_effort::normalize(&mut ctx, disable_thinking);
        }
        if nemotron {
            super::nemotron_effort::normalize(&mut ctx, disable_thinking);
        }
        if disable_thinking
            && !ctx.contains_key("enable_thinking")
            && !ctx.contains_key("reasoning_effort")
        {
            ctx.insert("enable_thinking".into(), Value::Bool(false));
            if tok.token_to_id("<|message_user|>").is_some() {
                ctx.insert("reasoning_effort".into(), Value::Str("none".into()));
            }
        }
        Ok(ctx)
    }
}

/// Render and tokenize a single CLI prompt (`rustmlx generate`) via Jinja2 when enabled and a
/// template is available (`--chat-template` override or embedded `tok.chat_template()`).
pub fn encode_cli_chat_prompt(
    tok: &Tokenizer,
    is_qwen4: bool,
    system_prompt: Option<&str>,
    user_prompt: &str,
    template_override: Option<&str>,
    kwargs_json: Option<&str>,
) -> Result<Option<Vec<u32>>> {
    let cfg = ChatRenderConfig::build(tok, is_qwen4, true, template_override, kwargs_json)?;
    let Some(tmpl) = cfg.default_template.as_ref() else {
        return Ok(None);
    };
    let mut msgs = Vec::with_capacity(2);
    if let Some(sys) = system_prompt {
        msgs.push(Value::Map(vec![
            ("role".into(), Value::Str("system".into())),
            ("content".into(), Value::Str(sys.to_string())),
        ]));
    }
    msgs.push(Value::Map(vec![
        ("role".into(), Value::Str("user".into())),
        ("content".into(), Value::Str(user_prompt.to_string())),
    ]));
    let base_ctx = cfg.build_base_context(tok, None, None, false, cfg.default_harmony, cfg.default_nemotron)?;
    let rendered = render_with_msgs(tmpl, &base_ctx, &msgs, true)?;
    Ok(Some(tok.encode_rendered_chat(&crate::vision::expand_media_marker(tok, &rendered))?))
}

/// Declare tools for a template that never reads `tools`. DeepSeek templates render native
/// tool history themselves, so only the declaration block is merged into the system message;
/// any other template gets the whole conversation rewritten by `apply_tools_to_messages`.
/// Returns the `(Jinja messages, flat messages)` pair to render.
fn polyfill_tools(
    json_msgs: &[Json],
    flat_msgs: &[ChatMessage],
    raw_messages_json: Option<&Json>,
    tools: &[ToolDef],
    choice: &ToolChoice,
    family: ToolFamily,
) -> (Vec<Json>, Vec<ChatMessage>) {
    if family != ToolFamily::DeepSeek {
        let mutated = apply_tools_to_messages(flat_msgs, raw_messages_json, tools, choice, family);
        return (synth_json_messages(&mutated), mutated);
    }
    let Some(block) = tool_system_block(tools, choice, family) else {
        return (json_msgs.to_vec(), flat_msgs.to_vec());
    };
    let mut flat = flat_msgs.to_vec();
    merge_system_block(&mut flat, &block);
    let mut json = json_msgs.to_vec();
    let sys = json.iter_mut().find(|m| m.get("role").and_then(Json::as_str) == Some("system"));
    match sys {
        Some(Json::Object(fields)) => match fields.iter_mut().find(|(k, _)| k == "content") {
            Some((_, Json::String(c))) => {
                if !c.is_empty() {
                    c.push_str("\n\n");
                }
                c.push_str(&block);
            }
            Some((_, Json::Array(parts))) => parts.push(Json::Object(vec![
                ("type".into(), Json::String("text".into())),
                ("text".into(), Json::String(format!("\n\n{block}"))),
            ])),
            Some((_, slot)) => *slot = Json::String(block),
            None => fields.push(("content".into(), Json::String(block))),
        },
        _ => json.insert(
            0,
            Json::Object(vec![
                ("role".into(), Json::String("system".into())),
                ("content".into(), Json::String(block)),
            ]),
        ),
    }
    (json, flat)
}

fn render_with_msgs(
    tmpl: &ChatTemplate,
    base: &HashMap<String, Value>,
    msgs: &[Value],
    add_gen_prompt: bool,
) -> Result<String> {
    let mut ctx = base.clone();
    ctx.insert("messages".into(), Value::List(msgs.to_vec()));
    if !add_gen_prompt || !ctx.contains_key("add_generation_prompt") {
        ctx.insert("add_generation_prompt".into(), Value::Bool(add_gen_prompt));
    }
    tmpl.render(ctx)
}

fn token_lcp(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

fn replace_msg_content(msg: &Value, new_content: &str) -> Value {
    let Value::Map(mut entries) = msg.clone() else {
        return msg.clone();
    };
    if let Some((_, v)) = entries.iter_mut().find(|(k, _)| k == "content") {
        *v = Value::Str(new_content.to_string());
    } else {
        entries.push(("content".into(), Value::Str(new_content.to_string())));
    }
    Value::Map(entries)
}

/// The request's `reasoning_effort` word (a top-level field or a template kwarg).
fn effort_word(root: &Json) -> Option<&str> {
    root.get("reasoning_effort").or_else(|| root.get("chat_template_kwargs").and_then(|k| k.get("reasoning_effort"))).and_then(Json::as_str)
}

/// gpt-oss Harmony framing, when the vocabulary has its message tokens.
pub fn harmony_protocol(tok: &Tokenizer) -> Option<ThoughtProtocol> {
    let id = |t: &str| tok.token_to_id(t);
    tok.token_to_id("<|return|>")?;
    tok.token_to_id("<|call|>")?;
    Some(ThoughtProtocol::Harmony {
        start_id: id("<|start|>")?,
        channel_id: id("<|channel|>")?,
        message_id: id("<|message|>")?,
        end_id: id("<|end|>")?,
        constrain_id: id("<|constrain|>")?,
        drop_reasoning: false,
    })
}

fn detect_rendered_protocol(
    tok: &Tokenizer,
    rendered: &str,
    disable_thinking: bool,
    template_has_bracket_think: bool,
) -> ThoughtProtocol {
    if let Some(ThoughtProtocol::Harmony { start_id, channel_id, message_id, end_id, constrain_id, .. }) = harmony_protocol(tok) {
        return ThoughtProtocol::Harmony { start_id, channel_id, message_id, end_id, constrain_id, drop_reasoning: disable_thinking };
    }
    if tok.token_to_id("<|start|>").is_some()
        && let (Some(msg_id), Some(eot_id)) =
            (tok.token_to_id("<|message|>"), tok.token_to_id("<|eot|>"))
    {
        if rendered.ends_with("to=user<|message|>") {
            return ThoughtProtocol::XmlThink { prefilled_open: false };
        }
        return ThoughtProtocol::MuseAtem { msg_id, eot_id, eom_id: tok.token_to_id("<|eom|>") };
    }
    if tok.token_to_id("<|turn>").is_some()
        && let (Some(open_id), Some(close_id)) =
            (tok.token_to_id("<|channel>"), tok.token_to_id("<channel|>"))
    {
        return ThoughtProtocol::GemmaChannel { open_id, close_id };
    }
    if tok.token_to_id("<|message_user|>").is_some()
        && let (Some(thought_id), Some(model_id), Some(end_msg_id)) = (
            tok.token_to_id("<|message_thought|>")
                .or_else(|| tok.token_to_id("<|content_thinking|>")),
            tok.token_to_id("<|message_model|>"),
            tok.token_to_id("<|end_message|>"),
        )
    {
        if disable_thinking && rendered.ends_with("<|content_text|>") {
            return ThoughtProtocol::XmlThink { prefilled_open: false };
        }
        return ThoughtProtocol::Inkling2 {
            thought_id,
            model_id,
            content_id: tok.token_to_id("<|content_text|>"),
            end_msg_id,
            end_sample_id: tok.token_to_id("<|content_model_end_sampling|>"),
        };
    }

    let trimmed = rendered.trim_end_matches([' ', '\t', '\r', '\n']);
    if let Some(protocol) = bracket_think_protocol(tok, template_has_bracket_think, rendered) {
        return protocol;
    }
    let prefilled_open = trimmed.ends_with("<think>") && !trimmed.ends_with("</think>");
    ThoughtProtocol::XmlThink { prefilled_open }
}

/// The Mistral `[THINK]` protocol, when the vocabulary has both tags and the chat template
/// actually uses them (its source spells `[THINK]`, or the rendered prompt ends with one).
/// Models that share the vocabulary but do not think (Devstral, Small 3.2) and templates that
/// prefill `<think>` stay on the `<think>` checks.
pub fn bracket_think_protocol(tok: &Tokenizer, template_has_bracket_think: bool, rendered: &str) -> Option<ThoughtProtocol> {
    if tok.token_to_id(BRACKET_OPEN).is_none() || tok.token_to_id(BRACKET_CLOSE).is_none() {
        return None;
    }
    let prefilled_open = rendered.trim_end().ends_with(BRACKET_OPEN);
    (template_has_bracket_think || prefilled_open).then_some(ThoughtProtocol::BracketThink { prefilled_open })
}
