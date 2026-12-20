//! Tool calls on a model whose template opens `<think>` in the prompt, with reasoning not split
//! (`reasoning_format: none`): like llama-server, the tool-call parser does not try to tell
//! thoughts from the answer, so a forced call is returned as `tool_calls`.
#![allow(clippy::unwrap_used, clippy::expect_used)]

#[path = "support/agentic.rs"]
mod agentic;

use agentic::{build_agentic_tokenizer_with, build_tiny_model, http_raw};
use rustmlx::Device;
use rustmlx::json::{self, Json};
use rustmlx::serve::{ServeConfig, ShutdownHandle, serve_with_listener};
use std::net::TcpListener;
use std::sync::mpsc;

const PREFILLED_THINK: &str = "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}{% if tools %}<tool_call>{% endif %}{% if add_generation_prompt %}<|im_start|>assistant\n<think>\n{% endif %}";

#[test]
fn forced_call_after_a_prefilled_think_is_a_tool_call_with_reasoning_not_split() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let (ready_tx, ready_rx) = mpsc::channel::<ShutdownHandle>();
    let server = std::thread::spawn(move || {
        let tok = build_agentic_tokenizer_with(Some(PREFILLED_THINK));
        let model = build_tiny_model(Device::Gpu);
        let cfg = ServeConfig { slots: 1, ctx_size: 2048, default_max_tokens: 96, api_key: Some("test-key".into()), ..ServeConfig::default() };
        let (_h, res) = serve_with_listener(listener, &model, &tok, cfg, Some(ready_tx)).unwrap();
        res.unwrap();
    });
    let handle = ready_rx.recv().unwrap();
    let body = r#"{"messages":[{"role":"user","content":"Check prod"}],"max_tokens":96,"temperature":0.0,
        "reasoning_format":"none",
        "tools":[{"type":"function","function":{"name":"get_status","strict":true,
            "parameters":{"type":"object","properties":{"env":{"const":"prod"}},"required":["env"],"additionalProperties":false}}}],
        "tool_choice":"required","parallel_tool_calls":false}"#;
    let (st, resp) = http_raw(handle.local_addr(), "/v1/chat/completions", body);
    assert_eq!(st, 200, "{resp}");
    let j = json::parse(&resp).unwrap();
    let ch = &j.get("choices").unwrap().as_array().unwrap()[0];
    assert_eq!(ch.get("finish_reason").and_then(Json::as_str), Some("tool_calls"), "{resp}");
    let calls = ch.get("message").unwrap().get("tool_calls").and_then(Json::as_array).expect("tool_calls");
    assert_eq!(calls[0].get("function").unwrap().get("name").and_then(Json::as_str), Some("get_status"));
    handle.shutdown();
    server.join().unwrap();
}
