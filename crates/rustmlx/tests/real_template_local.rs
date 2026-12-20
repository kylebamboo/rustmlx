//! The REAL chat templates of Muse Glimmer 1.5, Mistral Small 4, Nemotron-3 Nano, Nanbeige4.3 and LFM2 (the last two under non-permissive or separate licences: only synthetic stand-ins are committed), read from the model files, rendered by the
//! Jinja engine and compared with goldens that Python jinja2 made from the same templates. Neither the template
//! text nor the goldens are committed (the committed fixtures are synthetic, see `tests/muse15_template.rs`,
//! `tests/mistral4_template.rs` and `tests/nemotron_h/template.rs`, `tests/nanbeige.rs`; Nemotron's is under the NVIDIA Open Model License): generate the goldens locally with
//!
//! `python3 scripts/gen_template_fixtures.py local`   (needs `pip install jinja2==3.1.6`)
//!
//! which writes `tests/fixtures/local/{muse15,small4,nemotron,nanbeige,minicpm5,lfm2}_cases.json` (git-ignored) from the GGUF under
//! `$RUSTMLX_MODELS_DIR` (default `$HOME/models`): `Muse-Glimmer-1.5-30B-GGUF/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`,
//! `Mistral-Small-4-GGUF/*-00001-of-00002.gguf` `Nemotron-3-Nano-GGUF/Nemotron-3-Nano-30B-A3B-Q4_K_M.gguf` `Nanbeige4.3-3B-GGUF/Nanbeige4.3-3B-Q4_K_M.gguf` and `LFM2-8B-A1B-GGUF/LFM2-8B-A1B-Q4_K_M.gguf`. Only the header is read (the weights stay unloaded). Each
//! test prints why it skipped when the model file or the goldens are absent.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use rustmlx::Device;
use rustmlx::gguf::Gguf;
use rustmlx::json::{self, Json};
use rustmlx::serve::chat::ChatRenderConfig;
use rustmlx::tokenizer::Tokenizer;
use rustmlx::tokenizer::jinja::ChatTemplate;
use std::path::{Path, PathBuf};

fn models_dir() -> PathBuf {
    std::env::var_os("RUSTMLX_MODELS_DIR")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join("models")))
        .unwrap_or_default()
}

fn first_match(dir: &Path, sub: &str, suffix: &str) -> Option<PathBuf> {
    let mut names: Vec<PathBuf> = std::fs::read_dir(dir.join(sub)).ok()?.filter_map(|e| e.ok()).map(|e| e.path()).collect();
    names.sort();
    names.into_iter().find(|p| p.file_name().is_some_and(|n| n.to_string_lossy().ends_with(suffix) && !n.to_string_lossy().starts_with("mmproj")))
}

/// Tokenizer (and so the embedded template) of the real model, plus the local goldens; `None` with a message when
/// either is missing.
fn load(tag: &str, sub: &str, suffix: &str) -> Option<(Tokenizer, Json)> {
    let Some(path) = first_match(&models_dir(), sub, suffix) else {
        eprintln!("{tag}: no GGUF under {}/{sub} (set RUSTMLX_MODELS_DIR); skipped", models_dir().display());
        return None;
    };
    let goldens = Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("tests/fixtures/local/{tag}_cases.json"));
    let Ok(bytes) = std::fs::read(&goldens) else {
        eprintln!("{tag}: {} missing; run `python3 scripts/gen_template_fixtures.py local`; skipped", goldens.display());
        return None;
    };
    let g = Gguf::open(&path, Device::Cpu).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    eprintln!("{tag}: {}", path.display());
    Some((tok, json::parse_bytes(&bytes).unwrap()))
}

fn check(tag: &str, tok: &Tokenizer, goldens: &Json) -> usize {
    let t = ChatTemplate::parse(tok.chat_template().expect("the GGUF carries a chat template")).unwrap();
    let cases: Vec<(String, &Json)> = match goldens {
        Json::Object(m) => m.iter().map(|(k, v)| (k.clone(), v)).collect(),
        Json::Array(a) => a.iter().enumerate().map(|(i, v)| (i.to_string(), v)).collect(),
        _ => panic!("goldens are an object or an array"),
    };
    for (name, case) in &cases {
        let got = t.render_json(case.get("ctx").unwrap());
        match (case.get("out").and_then(Json::as_str), case.get("error").and_then(Json::as_str)) {
            (Some(want), _) => assert_eq!(got.unwrap(), want, "{tag} case {name}"),
            (None, Some(msg)) => { let e = got.unwrap_err().to_string(); assert!(e.contains(msg), "{tag} case {name}: {e}") },
            _ => panic!("{tag} case {name} has neither out nor error"),
        }
    }
    cases.len()
}

#[test]
fn real_muse15_template_matches_python_jinja2() {
    let Some((tok, goldens)) = load("muse15", "Muse-Glimmer-1.5-30B-GGUF", "-Q4_K.gguf") else { return };
    let n = check("muse15", &tok, &goldens);
    // the serve-side detections key on the real template's source
    let cfg = ChatRenderConfig::build(&tok, false, true, None, None).unwrap();
    assert!(cfg.default_reads_effort && !cfg.default_small4_effort);
    eprintln!("muse15: {n} cases identical to jinja2");
}

#[test]
fn real_mistral_small4_template_matches_python_jinja2() {
    let Some((tok, goldens)) = load("small4", "Mistral-Small-4-GGUF", "-00001-of-00002.gguf") else { return };
    let n = check("small4", &tok, &goldens);
    let cfg = ChatRenderConfig::build(&tok, false, true, None, None).unwrap();
    assert!(cfg.default_small4_effort && !cfg.default_reads_effort);
    assert!(ChatTemplate::parse(tok.chat_template().unwrap()).unwrap().mentions_bracket_think());
    eprintln!("small4: {n} cases identical to jinja2");
}

#[test]
fn real_nemotron_template_matches_python_jinja2() {
    let Some((tok, goldens)) = load("nemotron", "Nemotron-3-Nano-GGUF", "-Q4_K_M.gguf") else { return };
    let n = check("nemotron", &tok, &goldens);
    let src = tok.chat_template().unwrap();
    assert!(src.contains("truncate_history_thinking") && src.contains("enable_thinking"));
    eprintln!("nemotron: {n} cases identical to jinja2");
}

#[test]
fn real_nanbeige_template_matches_python_jinja2() {
    let Some((tok, goldens)) = load("nanbeige", "Nanbeige4.3-3B-GGUF", "-Q4_K_M.gguf") else { return };
    let n = check("nanbeige", &tok, &goldens);
    let src = tok.chat_template().unwrap();
    assert!(src.contains("tool_call_format") && src.contains("enable_thinking"));
    eprintln!("nanbeige: {n} cases identical to jinja2");
}

#[test]
fn real_minicpm5_template_matches_python_jinja2() {
    let Some((tok, goldens)) = load("minicpm5", "MiniCPM5-15B-A2.5B-GGUF", "-Q4_K_M.gguf") else { return };
    let n = check("minicpm5", &tok, &goldens);
    assert!(rustmlx::serve::tools::ToolFamily::detect(&tok, false) == rustmlx::serve::tools::ToolFamily::MiniCpm);
    eprintln!("minicpm5: {n} cases identical to jinja2");
}

#[test]
fn real_lfm2_template_matches_python_jinja2() {
    let Some((tok, goldens)) = load("lfm2", "LFM2-8B-A1B-GGUF", "-Q4_K_M.gguf") else { return };
    let n = check("lfm2", &tok, &goldens);
    let src = tok.chat_template().unwrap();
    assert!(src.contains("tool_list_start") && src.contains("tool_response_start"));
    eprintln!("lfm2: {n} cases identical to jinja2");
}
