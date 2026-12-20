//! MiniCPM5-MoE (`minicpm5_moe`; docs/FP_CONTRACT_MINICPM5.md): a tiny random model against a float64
//! transformers reference (scripts/gen_minicpm5_fixture.py), GPU == CPU, prefill == decode.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use rustmlx::gguf::Gguf;
use rustmlx::{Device, Dtype};

static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn fixture(name: &str) -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/minicpm5_tiny").join(name)
}

fn read_npy(name: &str) -> (Vec<usize>, Vec<f32>) {
    let b = std::fs::read(fixture(name)).unwrap();
    let hlen = u16::from_le_bytes([b[8], b[9]]) as usize;
    let header = std::str::from_utf8(&b[10..10 + hlen]).unwrap();
    let shape = header.split("'shape': (").nth(1).unwrap().split(')').next().unwrap().split(',').filter_map(|s| s.trim().parse().ok()).collect();
    (shape, b[10 + hlen..].as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect())
}

fn tokens() -> Vec<u32> {
    let s = std::fs::read_to_string(fixture("tokens.json")).unwrap();
    s.trim().trim_matches(['[', ']']).split(',').map(|x| x.trim().parse().unwrap()).collect()
}

#[test]
fn tiny_model_matches_torch_reference() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let toks = tokens();
    let (_, want) = read_npy("ref_logits.npy");
    let mut got = vec![];
    for dev in [Device::Cpu, Device::Gpu] {
        let m = Gguf::open(fixture("model.gguf"), dev).unwrap().load_model().unwrap();
        assert!(m.layers.iter().all(|l| l.attn().is_some_and(|a| a.output_gate)));
        let kv = || m.new_cache_with(rustmlx::kvcache::KvCacheConfig { store_dtype: Some(Dtype::F32), ..Default::default() }).unwrap();
        let all = m.forward(&toks, &mut kv(), false).unwrap().to_vec().unwrap();
        let mut c = kv();
        let step: Vec<f32> = toks.iter().flat_map(|&t| m.forward(&[t], &mut c, false).unwrap().to_vec().unwrap()).collect();
        let worst = all.iter().zip(&step).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        assert!(worst < 2e-4, "{dev:?}: cached prefill vs decode differ by {worst}");
        assert!(m.adapter_unsupported_arch().is_some_and(|a| a.contains("MiniCPM5")));
        got.push(all);
    }
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&got[0]), bits(&got[1]), "GPU != CPU");
    let worst = got[0].iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    let scale = want.iter().fold(0f32, |m, x| m.max(x.abs()));
    eprintln!("max |rustmlx - torch f64| = {worst:e} (logit scale {scale})");
    assert!(worst < 1e-4 * scale.max(1.0), "logits differ from the f64 reference by {worst}");
}

/// MiniCPM5's `<function name=..><param name=..>` calls: detection from the template, streaming parse (CDATA,
/// type coercion, two calls), history rendering round trip and a compilable grammar.
#[test]
fn minicpm_tool_family_parses_renders_and_constrains() {
    use rustmlx::json;
    use rustmlx::serve::tools::format::render_calls;
    use rustmlx::serve::tools::{ToolChoice, ToolDef, ToolFamily, ToolStreamParser, compile_tool_grammar};
    let schema = json::parse(r#"{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"},"note":{"type":"string"}}}"#).unwrap();
    let defs = vec![ToolDef { name: "get_weather".into(), description: "w".into(), parameters: schema, strict: false }];
    let mut p = ToolStreamParser::new(true, ToolFamily::MiniCpm, defs.clone(), 1);
    let (c, _) = p.push("Sure. <function name=\"get_weather\"><param name=\"city\">Paris</param><param name=\"days\">3</param>");
    assert_eq!(c, "Sure. ");
    let (_, d) = p.push("<param name=\"note\"><![CDATA[a < b\nline2]]></param></function>\n<function name=\"get_weather\"><param name=\"city\">Rome</param></function>");
    assert!(!d.is_empty());
    let calls = p.completed_calls();
    assert_eq!(calls.len(), 2);
    assert_eq!(calls[0].arguments_json, r#"{"city":"Paris","days":3,"note":"a < b\nline2"}"#);
    assert_eq!(calls[1].arguments_json, r#"{"city":"Rome"}"#);
    let text = render_calls(ToolFamily::MiniCpm, &[("get_weather".into(), r#"{"city":"Paris","note":"x\ny"}"#.into())]);
    assert_eq!(text, "<function name=\"get_weather\"><param name=\"city\">Paris</param><param name=\"note\"><![CDATA[x\ny]]></param></function>");
    let mut back = ToolStreamParser::new(true, ToolFamily::MiniCpm, defs.clone(), 2);
    back.push(&text);
    assert_eq!(back.completed_calls()[0].arguments_json, r#"{"city":"Paris","note":"x\ny"}"#);
    // token-sized chunks, with the call right at the start of the answer
    let mut q = ToolStreamParser::new(true, ToolFamily::MiniCpm, defs.clone(), 3);
    let (mut content, src) = (String::new(), "<function name=\"get_weather\"><param name=\"city\">Paris</param></function>");
    for chunk in src.as_bytes().chunks(3) {
        content.push_str(&q.push(std::str::from_utf8(chunk).unwrap()).0);
    }
    assert_eq!((content.as_str(), q.completed_calls().len()), ("", 1));
    for choice in [ToolChoice::Required, ToolChoice::Auto] {
        assert!(compile_tool_grammar(&defs, &choice, ToolFamily::MiniCpm).unwrap().is_some() || matches!(choice, ToolChoice::Auto));
    }
}

fn fixture_bytes(name: &str) -> Vec<u8> {
    std::fs::read(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures").join(name)).unwrap()
}

/// A synthetic stand-in for the MiniCPM5 chat template byte for byte against Python jinja2 (the real template:
/// `tests/real_template_local.rs`).
#[test]
fn template_renders_byte_exact_against_python_jinja2() {
    use rustmlx::json::{self, Json};
    let Json::Object(cases) = json::parse_bytes(&fixture_bytes("minicpm5_template_cases.json")).unwrap() else { panic!("cases are an object") };
    let t = rustmlx::tokenizer::jinja::ChatTemplate::parse(&String::from_utf8(fixture_bytes("minicpm5_chat_template.jinja")).unwrap()).unwrap();
    assert!(cases.len() >= 10);
    for (name, case) in &cases {
        let got = t.render_json(case.get("ctx").unwrap());
        match (case.get("out").and_then(Json::as_str), case.get("error").and_then(Json::as_str)) {
            (Some(want), _) => assert_eq!(got.unwrap(), want, "case {name}"),
            (None, Some(msg)) => assert!(format!("{:?}", got.unwrap_err()).contains(msg), "case {name}"),
            _ => panic!("case {name} has neither out nor error"),
        }
    }
}

/// Ids of the GGUF vocabulary (`minicpm5` pre-tokenizer) against llama.cpp's (ignored; RUSTMLX_MINICPM5_VOCAB).
#[test]
#[ignore]
fn gguf_tokenizer_matches_reference_ids() {
    use rustmlx::json::{self, Json};
    let path = std::env::var("RUSTMLX_MINICPM5_VOCAB").expect("RUSTMLX_MINICPM5_VOCAB");
    let tok = rustmlx::tokenizer::Tokenizer::from_gguf(&Gguf::open(path, Device::Cpu).unwrap()).unwrap();
    let Json::Object(cases) = json::parse_bytes(&fixture_bytes("minicpm5_tok_cases.json")).unwrap() else { panic!("cases are an object") };
    let mut bad = vec![];
    for (text, ids) in &cases {
        let want: Vec<u32> = ids.as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect();
        let got = tok.encode_with(text, false, true).unwrap();
        if got != want {
            bad.push(format!("{text:?}: got {got:?}, want {want:?}"));
        }
    }
    assert!(bad.is_empty(), "{} of {} differ:\n{}", bad.len(), cases.len(), bad.join("\n"));
}

/// Half-precision weights: the routing bias (and router) stay f32 whatever the activation dtype, and the logits
/// follow the f64 reference built from the same rounded weights.
#[test]
fn f16_file_keeps_the_routing_bias_f32() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let toks = tokens();
    let (_, want) = read_npy("ref_logits_f16.npy");
    for dev in [Device::Cpu, Device::Gpu] {
        let m = Gguf::open(fixture("model_f16.gguf"), dev).unwrap().load_model().unwrap();
        assert_eq!(m.activation_dtype(), Dtype::F16);
        let rustmlx::nn::FeedForward::Moe(moe) = &m.layers[1].mlp else { panic!("block 1 is sparse") };
        assert_eq!(moe.exp_probs_b.as_ref().unwrap().dtype(), Dtype::F32);
        let got = m.forward(&toks, &mut m.new_cache(), false).unwrap().to_vec().unwrap();
        let scale = want.iter().fold(0f32, |a, x| a.max(x.abs()));
        let worst = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        assert!(worst < 3e-2 * scale, "{dev:?}: f16 logits differ from the reference by {worst} (scale {scale})");
    }
}

/// `]]>` and `</function>` inside a value survive the render / parse round trip.
#[test]
fn minicpm_cdata_round_trips_hostile_values() {
    use rustmlx::json;
    use rustmlx::serve::tools::format::render_calls;
    use rustmlx::serve::tools::{ToolDef, ToolFamily, ToolStreamParser};
    let schema = json::parse(r#"{"type":"object","properties":{"a":{"type":"string"},"b":{"type":"string"}}}"#).unwrap();
    let defs = vec![ToolDef { name: "f".into(), description: "d".into(), parameters: schema, strict: false }];
    let args = r#"{"a":"x]]>y</function>z","b":"]]>"}"#;
    let text = render_calls(ToolFamily::MiniCpm, &[("f".into(), args.into())]);
    let mut p = ToolStreamParser::new(true, ToolFamily::MiniCpm, defs, 1);
    for chunk in text.as_bytes().chunks(5) {
        p.push(std::str::from_utf8(chunk).unwrap());
    }
    assert_eq!(p.completed_calls().len(), 1, "{text}");
    assert_eq!(p.completed_calls()[0].arguments_json, args);
}

/// Building an adapter fails up front, naming the architecture.
#[test]
fn adapters_are_refused_up_front() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let m = Gguf::open(fixture("model.gguf"), Device::Cpu).unwrap().load_model().unwrap();
    let e = rustmlx::lora::LoraAdapter::new(&m, rustmlx::lora::LoraConfig::default()).err().map(|e| e.to_string()).unwrap_or_default();
    assert!(e.contains("MiniCPM5"), "{e}");
}
