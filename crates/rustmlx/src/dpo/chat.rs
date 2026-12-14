//! Chat-template detection and `(prompt, chosen, rejected)` JSONL encoding across all 7
//! `rustmlx` chat formats (ChatML, DeepSeek-R1, Llama 4, Llama 3, Muse ATEM, Gemma 4, Inkling 2)
//! plus `--raw`.

use super::PreferencePair;
use crate::json;
use crate::tokenizer::Tokenizer;
use crate::{Error, Result};

/// `(user_open, assistant_open)` and `turn_close` delimiters detected from a [`Tokenizer`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct ChatDelimiters {
    pub user_open: &'static str,
    pub assistant_open: &'static str,
    pub turn_close: &'static str,
}

impl ChatDelimiters {
    /// Auto-detect chat delimiters from `tok`'s special tokens, or `Err(Error::Format)` when
    /// none of the 7 known chat templates is present.
    pub fn detect(tok: &Tokenizer) -> Result<Self> {
        if tok.token_to_id("<|im_start|>").is_some() {
            Ok(ChatDelimiters {
                user_open: "<|im_start|>user\n",
                assistant_open: "<|im_end|>\n<|im_start|>assistant\n",
                turn_close: "<|im_end|>",
            })
        } else if tok.token_to_id("<｜User｜>").is_some() && tok.token_to_id("<｜Assistant｜>").is_some() {
            let user_open = if tok.token_to_id("<｜begin▁of▁sentence｜>").is_some() {
                "<｜begin▁of▁sentence｜><｜User｜>"
            } else {
                "<｜User｜>"
            };
            let assistant_open = if tok.token_to_id("<think>").is_some() {
                "<｜Assistant｜><think>\n"
            } else {
                "<｜Assistant｜>"
            };
            Ok(ChatDelimiters { user_open, assistant_open, turn_close: "<｜end▁of▁sentence｜>" })
        } else if tok.token_to_id("<|header_start|>").is_some() && tok.token_to_id("<|eot|>").is_some() {
            let user_open = if tok.token_to_id("<|begin_of_text|>").is_some() {
                "<|begin_of_text|><|header_start|>user<|header_end|>\n\n"
            } else {
                "<|header_start|>user<|header_end|>\n\n"
            };
            Ok(ChatDelimiters {
                user_open,
                assistant_open: "<|eot|><|header_start|>assistant<|header_end|>\n\n",
                turn_close: "<|eot|>",
            })
        } else if tok.token_to_id("<|start_header_id|>").is_some() {
            Ok(ChatDelimiters {
                user_open: "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n",
                assistant_open: "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n",
                turn_close: "<|eot_id|>",
            })
        } else if tok.token_to_id("<|start|>").is_some()
            && tok.token_to_id("<|message|>").is_some()
            && tok.token_to_id("<|eot|>").is_some()
        {
            let user_open = if tok.token_to_id("<|begin_of_text|>").is_some() {
                "<|begin_of_text|><|start|>system<|message|>You are a helpful AI assistant.\nKnowledge cutoff: 2026-01-04.\n\nReasoning strength: high.\n\n# Valid recipients: \"self\", \"user\".<|eot|><|start|>user<|message|>"
            } else {
                "<|start|>system<|message|>You are a helpful AI assistant.\nKnowledge cutoff: 2026-01-04.\n\nReasoning strength: high.\n\n# Valid recipients: \"self\", \"user\".<|eot|><|start|>user<|message|>"
            };
            Ok(ChatDelimiters {
                user_open,
                assistant_open: "<|eot|><|start|>assistant to=user<|message|>",
                turn_close: "<|eot|>",
            })
        } else if tok.token_to_id("<|turn>").is_some() && tok.token_to_id("<turn|>").is_some() {
            let user_open = if tok.token_to_id("<bos>").is_some() { "<bos><|turn>user\n" } else { "<|turn>user\n" };
            let assistant_open = if tok.token_to_id("<|channel>").is_some() && tok.token_to_id("<channel|>").is_some() {
                "<turn|>\n<|turn>model\n<|channel>thought\n<channel|>"
            } else {
                "<turn|>\n<|turn>model\n"
            };
            Ok(ChatDelimiters { user_open, assistant_open, turn_close: "<turn|>" })
        } else if tok.token_to_id("<|message_user|>").is_some() && tok.token_to_id("<|message_model|>").is_some() {
            let turn_close = if tok.token_to_id("<|content_model_end_sampling|>").is_some() {
                "<|content_model_end_sampling|>"
            } else {
                "<|end_message|>"
            };
            Ok(ChatDelimiters {
                user_open: "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|><|message_user|><|content_text|>",
                assistant_open: "<|end_message|><|message_model|><|content_text|>",
                turn_close,
            })
        } else {
            Err(Error::Format(
                "unknown chat format (no ChatML, DeepSeek, Llama 3/4, Muse ATEM, Gemma 4, or Inkling 2 special tokens; pass --raw)".into(),
            ))
        }
    }

    /// Raw (no chat template) delimiter wrapper.
    pub fn raw() -> Self {
        ChatDelimiters { user_open: "", assistant_open: "", turn_close: "" }
    }

    /// Encode `(prompt, chosen, rejected)` into a validated [`PreferencePair`].
    pub fn encode_pair(&self, tok: &Tokenizer, prompt: &str, chosen: &str, rejected: &str) -> Result<PreferencePair> {
        let p_str = format!("{}{prompt}{}", self.user_open, self.assistant_open);
        let c_str = format!("{p_str}{chosen}{}", self.turn_close);
        let r_str = format!("{p_str}{rejected}{}", self.turn_close);
        let p_ids = tok.encode(&p_str, false)?;
        let c_ids = tok.encode(&c_str, false)?;
        let r_ids = tok.encode(&r_str, false)?;
        if c_ids.get(..p_ids.len()) != Some(&p_ids[..]) || r_ids.get(..p_ids.len()) != Some(&p_ids[..]) {
            return Err(Error::Format(format!(
                "prompt tokens are not a clean prefix of chosen/rejected sequence for prompt {prompt:?}"
            )));
        }
        PreferencePair::new(p_ids.len(), c_ids, r_ids)
    }
}

/// Parse a JSONL file of `{"prompt": "...", "chosen": "...", "rejected": "..."}` lines.
pub fn parse_preference_jsonl(text: &str, source: &str) -> Result<Vec<(String, String, String)>> {
    let mut out = Vec::new();
    for (idx, line) in text.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let j = json::parse(line).map_err(|e| Error::Format(format!("{source}:{}: {e}", idx + 1)))?;
        let field = |k: &str| {
            j.get(k)
                .and_then(|v| v.as_str())
                .map(str::to_string)
                .ok_or_else(|| Error::Format(format!("{source}:{}: missing string \"{k}\"", idx + 1)))
        };
        out.push((field("prompt")?, field("chosen")?, field("rejected")?));
    }
    if out.is_empty() {
        return Err(Error::Format(format!("{source}: no preference pairs found")));
    }
    Ok(out)
}
