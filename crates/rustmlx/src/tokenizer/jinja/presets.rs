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

/// Resolve a named preset (`--chat-template <name>` or a short `tokenizer.chat_template` value).
pub fn resolve_preset(name: &str) -> Option<&'static str> {
    match name.trim().to_ascii_lowercase().as_str() {
        "chatml" => Some(PRESET_CHATML),
        "qwen" | "qwen2" | "qwen2.5" | "qwen3" | "qwen3.5" => Some(PRESET_QWEN3),
        "qwen4" => Some(PRESET_QWEN4),
        "llama3" | "llama-3" | "llama-v3" => Some(PRESET_LLAMA3),
        "llama4" | "llama-4" => Some(PRESET_LLAMA4),
        "gemma" | "gemma2" | "gemma-2" | "gemma3" | "gemma-3" => Some(PRESET_GEMMA),
        "gemma4" | "gemma-4" => Some(PRESET_GEMMA4),
        "deepseek" | "deepseek3" | "deepseek-v3" | "deepseek-r1" => Some(PRESET_DEEPSEEK_R1),
        "inkling2" | "inkling-2" => Some(PRESET_INKLING2),
        "muse" | "muse-glimmer" | "atem" => Some(PRESET_MUSE),
        "mistral" | "mistral-v3" | "mistral-v3-tekken" | "mistral-v7-tekken" | "mistral3" | "ministral3" => Some(PRESET_MISTRAL_V3),
        "phi3" | "phi-3" => Some(PRESET_PHI3),
        "phi4" | "phi-4" => Some(PRESET_PHI4),
        "zephyr" => Some(PRESET_ZEPHYR),
        _ => None,
    }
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
        Some(PRESET_MISTRAL_V3)
    } else {
        None
    }
}
