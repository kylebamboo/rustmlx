//! Built-in Jinja2 chat template presets (`--chat-template <name>`, GGUF short-name resolution,
//! and special-token vocabulary fallback when a checkpoint omits `tokenizer.chat_template`).

use crate::tokenizer::Tokenizer;

pub const PRESET_CHATML: &str = "\
{%- for message in messages -%}
<|im_start|>{{ message.role }}\n{{ message.content }}<|im_end|>\n\
{%- endfor -%}
{%- if add_generation_prompt -%}
<|im_start|>assistant\n\
{%- endif -%}";

pub const PRESET_QWEN3: &str = "\
{%- for message in messages -%}
<|im_start|>{{ message.role }}\n\
{%- if message.role == 'assistant' and message.reasoning_content is defined and message.reasoning_content -%}
<think>\n{{ message.reasoning_content | trim }}\n</think>\n\n{{ message.content | lstrip }}\
{%- else -%}
{{ message.content }}\
{%- endif -%}<|im_end|>\n\
{%- endfor -%}
{%- if add_generation_prompt -%}
<|im_start|>assistant\n\
{%- if enable_thinking is defined and enable_thinking is false -%}
<think>\n\n</think>\n\n\
{%- endif -%}
{%- endif -%}";

pub const PRESET_QWEN4: &str = "\
{%- set eff = 'off' if (enable_thinking is defined and enable_thinking is false) else (reasoning_effort | default('high', true)) -%}
{%- if not messages or messages[0].role != 'system' -%}
<|im_start|>system\nReasoning effort is set to {{ eff }}.<|im_end|>\n\
{%- endif -%}
{%- for message in messages -%}
<|im_start|>{{ 'system' if message.role == 'developer' else message.role }}\n\
{%- if message.role == 'assistant' -%}
<think>{{ (message.reasoning_content | default(message.reasoning, true) | default('', true)) | trim }}</think>{{ message.content | trim }}\
{%- else -%}
{{ message.content }}\
{%- endif -%}<|im_end|>\n\
{%- endfor -%}
{%- if add_generation_prompt -%}
<|im_start|>assistant\n<think>{%- if eff == 'off' -%}</think>{%- endif -%}
{%- endif -%}";

pub const PRESET_LLAMA3: &str = "\
{{- bos_token -}}
{%- for message in messages -%}
<|start_header_id|>{{ message.role }}<|end_header_id|>\n\n{{ message.content | trim }}<|eot_id|>\
{%- endfor -%}
{%- if add_generation_prompt -%}
<|start_header_id|>assistant<|end_header_id|>\n\n\
{%- endif -%}";

pub const PRESET_LLAMA4: &str = "\
{{- bos_token -}}
{%- for message in messages -%}
<|header_start|>{{ message.role }}<|header_end|>\n\n{{ message.content | trim }}<|eot|>\
{%- endfor -%}
{%- if add_generation_prompt -%}
<|header_start|>assistant<|header_end|>\n\n\
{%- endif -%}";

pub const PRESET_GEMMA: &str = "\
{{- bos_token -}}
{%- set ns = namespace(sys='') -%}
{%- for message in messages -%}
{%- if message.role in ('system', 'developer') -%}
{%- set ns.sys = ns.sys + message.content + '\n\n' -%}
{%- else -%}
{%- set role = 'model' if message.role == 'assistant' else 'user' -%}
<start_of_turn>{{ role }}\n{{ ns.sys }}{{ message.content | trim }}<end_of_turn>\n\
{%- set ns.sys = '' -%}
{%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}
<start_of_turn>model\n\
{%- endif -%}";

pub const PRESET_GEMMA4: &str = "\
{{- bos_token -}}
{%- set think = enable_thinking | default(false) -%}
{%- set loop_messages = messages -%}
{%- if think or (messages and messages[0].role in ('system', 'developer')) -%}
<|turn>system\n\
{%- if think -%}<|think|>\n{%- endif -%}
{%- if messages and messages[0].role in ('system', 'developer') -%}
{{ messages[0].content | trim }}\
{%- set loop_messages = messages[1:] -%}
{%- endif -%}<turn|>\n\
{%- endif -%}
{%- for message in loop_messages -%}
{%- set role = 'model' if message.role == 'assistant' else message.role -%}
<|turn>{{ role }}\n\
{%- if role == 'model' and (message.reasoning_content or message.reasoning) -%}
<|channel>thought\n{{ message.reasoning_content or message.reasoning }}\n<channel|>\
{%- endif -%}
{{ message.content | trim }}<turn|>\n\
{%- endfor -%}
{%- if add_generation_prompt -%}
<|turn>model\n{%- if not think -%}<|channel>thought\n<channel|>{%- endif -%}
{%- endif -%}";

pub const PRESET_DEEPSEEK_R1: &str = "\
{{- bos_token -}}
{%- for message in messages -%}
{%- if message.role in ('system', 'developer') -%}
{{ message.content }}\n\
{%- elif message.role in ('user', 'tool') -%}
<｜User｜>{{ message.content }}\
{%- elif message.role == 'assistant' -%}
<｜Assistant｜>{{ message.content }}<｜end▁of▁sentence｜>\
{%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}
<｜Assistant｜><think>\n\
{%- if enable_thinking is defined and enable_thinking is false -%}</think>\n{%- endif -%}
{%- endif -%}";

pub const PRESET_INKLING2: &str = "\
{%- set eff = 0 if (enable_thinking is defined and enable_thinking is false) else (reasoning_effort | default(0.9, true)) -%}
{%- set ns = namespace(emitted=false) -%}
{%- for message in messages -%}
{%- if not ns.emitted and message.role != 'system' -%}
<|message_system|><|content_text|>Thinking effort level: {{ eff }}<|end_message|>\
{%- set ns.emitted = true -%}
{%- endif -%}
{%- if message.role == 'system' -%}
<|message_system|><|content_text|>{{ message.content }}<|end_message|>\
{%- elif message.role == 'user' -%}
<|message_user|><|content_text|>{{ message.content }}<|end_message|>\
{%- elif message.role == 'tool' -%}
<|message_tool|><|content_text|>{{ message.content }}<|end_message|>\
{%- elif message.role == 'assistant' -%}
{%- if message.reasoning_content -%}<|message_model|><|content_thinking|>{{ message.reasoning_content }}<|end_message|>{%- endif -%}
<|message_model|><|content_text|>{{ message.content }}<|end_message|><|content_model_end_sampling|>\
{%- endif -%}
{%- endfor -%}
{%- if not ns.emitted -%}
<|message_system|><|content_text|>Thinking effort level: {{ eff }}<|end_message|>\
{%- endif -%}";

pub const PRESET_MUSE: &str = "\
{{- bos_token -}}
{%- set rs = 'low' if (enable_thinking is defined and enable_thinking is false) else (reasoning_strength | default('high', true)) -%}
{%- set ns = namespace(has_sys=false) -%}
{%- for m in messages -%}{%- if m.role == 'system' -%}{%- set ns.has_sys = true -%}{%- endif -%}{%- endfor -%}
{%- if not ns.has_sys -%}
<|start|>system<|message|>You are a helpful AI assistant.\nKnowledge cutoff: 2026-01-04.\n\nReasoning strength: {{ rs }}.\n\n# Valid recipients: \"self\", \"user\".<|eot|>\
{%- endif -%}
{%- for message in messages -%}
{%- if message.role == 'system' -%}
<|start|>system<|message|>{{ message.content }}\n\nReasoning strength: {{ rs }}.\n\n# Valid recipients: \"self\", \"user\".<|eot|>\
{%- elif message.role == 'user' -%}
<|start|>user<|message|>{{ message.content }}<|eot|>\
{%- elif message.role == 'tool' -%}
<|start|>tool<|message|>{{ message.content }}<|eot|>\
{%- elif message.role == 'assistant' -%}
{%- if message.reasoning_content -%}<|start|>assistant to=self<|message|>{{ message.reasoning_content }}<|eom|>{%- endif -%}
<|start|>assistant to=user<|message|>{{ message.content }}<|eot|>\
{%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}<|start|>assistant{%- endif -%}";

pub const PRESET_MISTRAL_V3: &str = "\
{{- bos_token -}}
{%- set ns = namespace(sys='') -%}
{%- for message in messages -%}
{%- if message.role in ('system', 'developer') -%}
{%- set ns.sys = ns.sys + message.content + '\n\n' -%}
{%- elif message.role == 'user' -%}
[INST] {{ ns.sys }}{{ message.content }}[/INST]\
{%- set ns.sys = '' -%}
{%- elif message.role == 'assistant' -%}
 {{ message.content }}{{ eos_token }}\
{%- endif -%}
{%- endfor -%}";

/// Mistral v7-tekken (Mistral Small 3.x / `mistral3`): a `[SYSTEM_PROMPT]` block and no spaces
/// around the control tokens.
pub const PRESET_MISTRAL_V7_TEKKEN: &str = "\
{{- bos_token -}}
{%- for message in messages -%}
{%- if message.role in ('system', 'developer') -%}
[SYSTEM_PROMPT]{{ message.content }}[/SYSTEM_PROMPT]\
{%- elif message.role == 'user' -%}
[INST]{{ message.content }}[/INST]\
{%- elif message.role == 'assistant' -%}
{{ message.content }}{{ eos_token }}\
{%- endif -%}
{%- endfor -%}";

pub const PRESET_PHI3: &str = "\
{%- for message in messages -%}
<|{{ message.role }}|>\n{{ message.content }}<|end|>\n\
{%- endfor -%}
{%- if add_generation_prompt -%}<|assistant|>\n{%- endif -%}";

pub const PRESET_PHI4: &str = "\
{%- for message in messages -%}
<|im_start|>{{ message.role }}<|im_sep|>{{ message.content }}<|im_end|>\
{%- endfor -%}
{%- if add_generation_prompt -%}<|im_start|>assistant<|im_sep|>{%- endif -%}";

pub const PRESET_ZEPHYR: &str = "\
{%- for message in messages -%}
<|{{ message.role }}|>\n{{ message.content }}{{ eos_token }}\n\
{%- endfor -%}
{%- if add_generation_prompt -%}<|assistant|>\n{%- endif -%}";

/// Whether `s` looks like a Jinja2 template body rather than a preset alias name.
pub fn is_jinja_source(s: &str) -> bool {
    s.contains("{{") || s.contains("{%") || s.contains("{#")
}

/// Named presets as `(names, template)`; the first name is the canonical one ([`preset_names`]).
const PRESETS: &[(&[&str], &str)] = &[
    (&["chatml"], PRESET_CHATML),
    (&["qwen3", "qwen", "qwen2", "qwen2.5", "qwen3.5"], PRESET_QWEN3),
    (&["qwen4"], PRESET_QWEN4),
    (&["llama3", "llama-3", "llama-v3"], PRESET_LLAMA3),
    (&["llama4", "llama-4"], PRESET_LLAMA4),
    (&["gemma", "gemma2", "gemma-2", "gemma3", "gemma-3"], PRESET_GEMMA),
    (&["gemma4", "gemma-4"], PRESET_GEMMA4),
    (&["deepseek-r1", "deepseek", "deepseek3", "deepseek-v3"], PRESET_DEEPSEEK_R1),
    (&["inkling2", "inkling-2"], PRESET_INKLING2),
    (&["muse", "muse-glimmer", "atem"], PRESET_MUSE),
    (&["mistral-v3", "mistral", "mistral-v3-tekken"], PRESET_MISTRAL_V3),
    (&["mistral-v7-tekken", "mistral3", "ministral3"], PRESET_MISTRAL_V7_TEKKEN),
    (&["phi3", "phi-3"], PRESET_PHI3),
    (&["phi4", "phi-4"], PRESET_PHI4),
    (&["zephyr"], PRESET_ZEPHYR),
];

/// Resolve a named preset (`--chat-template <name>` or a short `tokenizer.chat_template` value).
pub fn resolve_preset(name: &str) -> Option<&'static str> {
    let name = name.trim().to_ascii_lowercase();
    PRESETS.iter().find(|(names, _)| names.contains(&name.as_str())).map(|&(_, t)| t)
}

/// Canonical preset names, comma-separated (for error messages and help text).
pub fn preset_names() -> String {
    PRESETS.iter().filter_map(|(names, _)| names.first().copied()).collect::<Vec<_>>().join(", ")
}

/// Infer a Jinja2 preset from `tok`'s special-token vocabulary when no `chat_template` metadata
/// is embedded in the GGUF header or HF checkpoint directory.
pub fn detect_fallback_preset(tok: &Tokenizer, is_qwen4: bool) -> Option<&'static str> {
    if tok.token_to_id("<|im_start|>").is_some() {
        if tok.token_to_id("<|im_sep|>").is_some() {
            Some(PRESET_PHI4)
        } else if is_qwen4 {
            Some(PRESET_QWEN4)
        } else if tok.token_to_id("<think>").is_some() && tok.token_to_id("</think>").is_some() {
            Some(PRESET_QWEN3)
        } else {
            Some(PRESET_CHATML)
        }
    } else if tok.token_to_id("<｜User｜>").is_some() && tok.token_to_id("<｜Assistant｜>").is_some() {
        Some(PRESET_DEEPSEEK_R1)
    } else if tok.token_to_id("<|header_start|>").is_some() && tok.token_to_id("<|eot|>").is_some() {
        Some(PRESET_LLAMA4)
    } else if tok.token_to_id("<|start_header_id|>").is_some() {
        Some(PRESET_LLAMA3)
    } else if tok.token_to_id("<|start|>").is_some()
        && tok.token_to_id("<|message|>").is_some()
        && tok.token_to_id("<|eot|>").is_some()
    {
        Some(PRESET_MUSE)
    } else if tok.token_to_id("<|turn>").is_some() && tok.token_to_id("<turn|>").is_some() {
        Some(PRESET_GEMMA4)
    } else if tok.token_to_id("<start_of_turn>").is_some() && tok.token_to_id("<end_of_turn>").is_some() {
        Some(PRESET_GEMMA)
    } else if tok.token_to_id("<|message_user|>").is_some() && tok.token_to_id("<|message_model|>").is_some() {
        Some(PRESET_INKLING2)
    } else if tok.token_to_id("<|user|>").is_some() && tok.token_to_id("<|end|>").is_some() {
        Some(PRESET_PHI3)
    } else if tok.token_to_id("[INST]").is_some() && tok.token_to_id("[/INST]").is_some() {
        if tok.token_to_id("[SYSTEM_PROMPT]").is_some() { Some(PRESET_MISTRAL_V7_TEKKEN) } else { Some(PRESET_MISTRAL_V3) }
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tokenizer::jinja::{Value, render_template};
    use std::collections::HashMap;

    fn msg(role: &str, content: &str) -> Value {
        Value::from_json(&crate::json::parse(&format!(r#"{{"role":"{role}","content":"{content}"}}"#)).unwrap())
    }

    /// Mistral v7-tekken: a `[SYSTEM_PROMPT]` block and no spaces around the control tokens
    /// (v3 folds the system text into the first `[INST]`).
    #[test]
    fn mistral_v7_tekken_differs_from_v3() {
        let render = |name: &str| {
            let mut ctx = HashMap::new();
            ctx.insert("bos_token".to_string(), Value::from_json(&crate::json::parse(r#""<s>""#).unwrap()));
            ctx.insert("eos_token".to_string(), Value::from_json(&crate::json::parse(r#""</s>""#).unwrap()));
            ctx.insert("messages".to_string(), Value::List(vec![msg("system", "sys"), msg("user", "hi"), msg("assistant", "yo"), msg("user", "more")]));
            render_template(resolve_preset(name).unwrap(), ctx).unwrap()
        };
        for name in ["mistral-v7-tekken", "mistral3", "ministral3"] {
            assert_eq!(render(name), "<s>[SYSTEM_PROMPT]sys[/SYSTEM_PROMPT][INST]hi[/INST]yo</s>[INST]more[/INST]", "{name}");
        }
        assert!(render("mistral-v3").starts_with("<s>[INST] sys\n\nhi[/INST]"));
    }
}
