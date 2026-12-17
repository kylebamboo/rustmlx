//! Jinja2 chat-template rendering, `ThoughtProtocol` detection, and exact Radix KV prefix-boundary
//! calculation for `rustmlx serve` and `rustmlx generate`.

use super::canonicalize::{
    anthropic_to_openai_messages, canonicalize_messages, synth_json_messages, tools_to_jinja_value,
};
use super::{ChatMessage, EncodedChat, ThoughtProtocol, encode_chat_messages};
use crate::json::{self, Json};
use crate::serve::tools::{ToolChoice, ToolDef, ToolFamily, apply_tools_to_messages};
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
    let toks = tok.encode_rendered_chat(rendered)?;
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
            });
        }

        let compile_src = |raw: &str| -> Result<ChatTemplate> {
            let src = if presets::is_jinja_source(raw) {
                raw
            } else {
                presets::resolve_preset(raw).ok_or_else(|| {
                    Error::InvalidArgument(format!(
                        "unknown chat template preset {raw:?} (expected Jinja source or preset: chatml, qwen3, qwen4, llama3, llama4, gemma, gemma4, deepseek-r1, inkling2, muse, mistral-v3, phi3, phi4, zephyr)"
                    ))
                })?
            };
            ChatTemplate::parse(src)
        };

        if let Some(ov) = template_override.map(str::trim).filter(|s| !s.is_empty()) {
            let compiled = compile_src(ov)?;
            return Ok(Self {
                use_jinja: true,
                default_template: Some(compiled),
                tool_use_template: None,
                default_kwargs,
                is_qwen4,
            });
        }

        let default_template = match tok.chat_template() {
            Some(raw) => Some(compile_src(raw)?),
            None => None,
        };
        let tool_use_template = match tok.chat_template_variant("tool_use") {
            Some(raw) => compile_src(raw).ok(),
            None => None,
        };

        Ok(Self {
            use_jinja: true,
            default_template,
            tool_use_template,
            default_kwargs,
            is_qwen4,
        })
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
            return encode_chat_messages(tok, &mutated, self.is_qwen4, disable_thinking);
        };

        let raw_json_msgs = match root.get("messages").and_then(Json::as_array) {
            Some(arr) => arr.to_vec(),
            None => synth_json_messages(raw_messages),
        };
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
    /// formatter otherwise.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_anthropic_request(
        &self,
        tok: &Tokenizer,
        root: &Json,
        parsed_msgs: &[ChatMessage],
        tool_defs: &[ToolDef],
        tool_choice: &ToolChoice,
        family: ToolFamily,
        disable_thinking: bool,
    ) -> Result<EncodedChat> {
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
                None,
                if active_tools { tool_defs } else { &[] },
                tool_choice,
                family,
            );
            return encode_chat_messages(tok, &with_tools, self.is_qwen4, disable_thinking);
        };

        let (json_msgs, flat_msgs) = anthropic_to_openai_messages(root)?;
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
        let (canon_parsed, had_arg_strings) = canonicalize_messages(raw_json_msgs, true);
        let base_ctx = self.build_base_context(tok, tools_val, req_root, disable_thinking)?;

        let (mut rendered, used_parse_args) =
            match render_with_msgs(tmpl, &base_ctx, &canon_parsed, true) {
                Ok(s) => (s, true),
                Err(first_err) if had_arg_strings => {
                    let (canon_raw, _) = canonicalize_messages(raw_json_msgs, false);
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
            canonicalize_messages(raw_json_msgs, false).0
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

        let protocol = detect_rendered_protocol(tok, &rendered, disable_thinking);
        Ok(EncodedChat {
            tokens,
            protocol,
            system_prefix_len,
            cache_control_prefix_len,
        })
    }

    fn build_base_context(
        &self,
        tok: &Tokenizer,
        tools_val: Option<Value>,
        req_root: Option<&Json>,
        disable_thinking: bool,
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
    let base_ctx = cfg.build_base_context(tok, None, None, false)?;
    let rendered = render_with_msgs(tmpl, &base_ctx, &msgs, true)?;
    Ok(Some(tok.encode_rendered_chat(&rendered)?))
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

fn detect_rendered_protocol(
    tok: &Tokenizer,
    rendered: &str,
    disable_thinking: bool,
) -> ThoughtProtocol {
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
    let prefilled_open = trimmed.ends_with("<think>") && !trimmed.ends_with("</think>");
    ThoughtProtocol::XmlThink { prefilled_open }
}
