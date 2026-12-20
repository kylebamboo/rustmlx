//! Plain answers, one call and parallel calls through the real serve path for the other call
//! formats (Hermes JSON, Qwen XML, Gemma 4, Llama `<|python_tag|>`), on a scripted model
//! (`tests/support/scripted.rs`): with `tools` on, a text answer ends at the end-of-turn token
//! with `finish_reason: stop` and the right `completion_tokens`, calls finish with `tool_calls`,
//! and streamed and not streamed requests agree.
#![allow(clippy::unwrap_used, clippy::expect_used)]

#[path = "support/agentic.rs"]
mod agentic;
#[path = "support/scripted.rs"]
mod scripted;

use rustmlx::Device;
use scripted::{READ_A, SHELL_LS, Vocab, both, compile_script, reply, scripted_model, serve};

/// Serve a vocabulary with a script: selector 1 is a text answer, 3 one call, 4 two calls.
fn run(vocab: Vocab, exclude: &[&str], scenarios: Vec<(&'static str, Vec<&'static str>)>, expect: [(&str, u64); 3], two: bool) {
    let exclude: Vec<String> = exclude.iter().map(|s| (*s).to_string()).collect();
    let (h, th) = serve(vocab, move |v| {
        let ex: Vec<&str> = exclude.iter().map(String::as_str).collect();
        let (flags, rules) = compile_script(v, &ex, &scenarios);
        scripted_model(Device::Gpu, v.size, &flags, &rules)
    });
    let addr = h.local_addr();
    assert_eq!(both(addr, "1", "auto", ""), reply("stop", "Hi", &[], expect[0].1), "{}", expect[0].0);
    assert_eq!(both(addr, "3", "auto", ""), reply("tool_calls", "", &[SHELL_LS], expect[1].1), "{}", expect[1].0);
    if two {
        assert_eq!(both(addr, "4", "auto", ""), reply("tool_calls", "", &[SHELL_LS, READ_A], expect[2].1), "{}", expect[2].0);
    }
    h.shutdown();
    th.join().unwrap();
}

const CHATML: &str = "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{{ messages[-1].content }}{% endif %}";

#[test]
fn hermes_json_calls_end_where_the_model_ends() {
    let v = Vocab::new(
        &["<|im_start|>", "<|im_end|>", "<tool_call>", "</tool_call>"],
        &["Hi", "\n{\"name\":\"shell\",\"arguments\":{\"command\":\"ls\"}}\n", "\n{\"name\":\"read_file\",\"arguments\":{\"path\":\"a.txt\"}}\n"],
        Some(CHATML),
    );
    let (tc, tce, end) = ("<tool_call>", "</tool_call>", "<|im_end|>");
    let (j1, j2) = ("\n{\"name\":\"shell\",\"arguments\":{\"command\":\"ls\"}}\n", "\n{\"name\":\"read_file\",\"arguments\":{\"path\":\"a.txt\"}}\n");
    let script = vec![("1", vec!["Hi", end]), ("3", vec![tc, j1, tce, end]), ("4", vec![tc, j1, tce, tc, j2, tce, end])];
    run(v, &["<|im_start|>", "<|im_end|>"], script, [("text", 1), ("call", 3), ("calls", 6)], true);
}

#[test]
fn qwen_xml_calls_end_where_the_model_ends() {
    let tpl = format!("{{# <tool_call> <function= <parameter= #}}{CHATML}");
    let v = Vocab::new(
        &["<|im_start|>", "<|im_end|>", "<tool_call>", "</tool_call>"],
        &[
            "Hi", "\n<function=shell>\n<parameter=command>\n", "ls", "\n</parameter>\n</function>\n",
            "\n<function=read_file>\n<parameter=path>\n", "a.txt",
        ],
        Some(&tpl),
    );
    let (tc, tce, end) = ("<tool_call>", "</tool_call>", "<|im_end|>");
    let (s1, v1, z, r1, v2) = ("\n<function=shell>\n<parameter=command>\n", "ls", "\n</parameter>\n</function>\n", "\n<function=read_file>\n<parameter=path>\n", "a.txt");
    let script = vec![
        ("1", vec!["Hi", end]), ("3", vec![tc, s1, v1, z, tce, end]),
        ("4", vec![tc, s1, v1, z, tce, tc, r1, v2, z, tce, end]),
    ];
    run(v, &["<|im_start|>", "<|im_end|>"], script, [("text", 1), ("call", 5), ("calls", 10)], true);
}

#[test]
fn gemma4_calls_end_where_the_model_ends() {
    let tpl = "{% for m in messages %}<|turn>{{ m.role }}\n{{ m.content }}<turn|>\n{% endfor %}{% if add_generation_prompt %}<|turn>model\n{{ messages[-1].content }}{% endif %}";
    let (call1, call2) = ("call:shell{command:<|\"|>ls<|\"|>}", "call:read_file{path:<|\"|>a.txt<|\"|>}");
    let v = Vocab::new(
        &["<|turn>", "<turn|>", "<|channel>", "<channel|>", "<|tool_call>", "<tool_call|>"],
        &["Hi", call1, call2],
        Some(tpl),
    );
    let (open, close, end) = ("<|tool_call>", "<tool_call|>", "<turn|>");
    let script = vec![("1", vec!["Hi", end]), ("3", vec![open, call1, close, end]), ("4", vec![open, call1, close, open, call2, close, end])];
    run(v, &["<|turn>", "<turn|>"], script, [("text", 1), ("call", 3), ("calls", 6)], true);
}

#[test]
fn llama_python_tag_calls_end_where_the_model_ends() {
    let tpl = "{% for m in messages %}<|start_header_id|>{{ m.role }}<|end_header_id|>\n\n{{ m.content }}<|eot_id|>{% endfor %}{% if add_generation_prompt %}<|start_header_id|>assistant<|end_header_id|>\n\n{{ messages[-1].content }}{% endif %}";
    let call = "{\"name\":\"shell\",\"parameters\":{\"command\":\"ls\"}}";
    let v = Vocab::new(
        &["<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>", "<|eom_id|>", "<|python_tag|>"],
        &["Hi", call],
        Some(tpl),
    );
    let script = vec![("1", vec!["Hi", "<|eot_id|>"]), ("3", vec!["<|python_tag|>", call, "<|eom_id|>"])];
    run(v, &["<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>"], script, [("text", 1), ("call", 2), ("", 0)], false);
}
