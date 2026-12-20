//! Nanbeige (`nanbeige`; docs/FP_CONTRACT_NANBEIGE.md): a tiny random looped Llama against a float64
//! PyTorch reference of the Hugging Face forward (scripts/gen_nanbeige_fixture.py), GPU == CPU, the
//! loop schedule and the refusals of the edits a shared-weight stack cannot take.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use rustmlx::gguf::Gguf;
use rustmlx::{Device, Dtype};

static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());
fn serial() -> std::sync::MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(|e| e.into_inner())
}

fn fixture(name: &str) -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/nanbeige_tiny").join(name)
}

/// A `.npy` of little-endian f32, C order: (shape, data).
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

fn check(model: &str, reference: &str) {
    let _g = serial();
    let toks = tokens();
    let (shape, want) = read_npy(reference);
    let mut got = vec![];
    for dev in [Device::Cpu, Device::Gpu] {
        let m = Gguf::open(fixture(model), dev).unwrap().load_model().unwrap();
        // f32 K/V rows: the default cache stores bf16, not the f64 reference
        let kv = || m.new_cache_with(rustmlx::kvcache::KvCacheConfig { store_dtype: Some(Dtype::F32), ..Default::default() }).unwrap();
        let all = m.forward(&toks, &mut kv(), false).unwrap().to_vec().unwrap();
        let mut c = kv();
        let step: Vec<f32> = toks.iter().flat_map(|&t| m.forward(&[t], &mut c, false).unwrap().to_vec().unwrap()).collect();
        let worst = all.iter().zip(&step).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        assert!(worst < 2e-4, "{model} {dev:?}: cached prefill vs decode differ by {worst}");
        got.push(all);
    }
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&got[0]), bits(&got[1]), "{model}: GPU != CPU");
    assert_eq!(got[0].len(), shape[0] * shape[1]);
    let worst = got[0].iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    let scale = want.iter().fold(0f32, |m, x| m.max(x.abs()));
    eprintln!("{model}: max |rustmlx - torch f64| = {worst:e} (logit scale {scale})");
    assert!(worst < 1e-4 * scale.max(1.0), "{model}: logits differ from the f64 reference by {worst}");
}

#[test]
fn looped_stack_matches_torch_reference() {
    check("model.gguf", "ref_logits.npy");
}

#[test]
fn skip_loop_final_norm_matches_torch_reference() {
    check("model_skip.gguf", "ref_logits_skip.npy");
}

#[test]
fn single_loop_with_tied_embeddings_matches_torch_reference() {
    check("model_tied.gguf", "ref_logits_tied.npy");
}

#[test]
fn loops_share_weights_and_own_kv_slots() {
    let _g = serial();
    let m = Gguf::open(fixture("model.gguf"), Device::Cpu).unwrap().load_model().unwrap();
    assert_eq!((m.layers.len(), m.config.num_layers), (3, 6));
    let skip = Gguf::open(fixture("model_skip.gguf"), Device::Cpu).unwrap().load_model().unwrap();
    let toks = tokens();
    let (a, b) = (m.forward(&toks, &mut m.new_cache(), true).unwrap().to_vec().unwrap(), skip.forward(&toks, &mut skip.new_cache(), true).unwrap().to_vec().unwrap());
    assert!(a.iter().zip(&b).any(|(x, y)| x != y), "the inter-loop norm must change the logits");
    // the second pass reads its own K/V rows: after a prefill every logical layer holds the tokens
    let mut c = m.new_cache();
    m.forward(&toks, &mut c, true).unwrap();
    assert_eq!(c.len(), toks.len());
}

#[test]
fn edits_that_assume_one_weight_set_per_layer_are_refused() {
    let _g = serial();
    use rustmlx::abliterate::{DirectionBundle, ExciseConfig, Rank1LoraConfig, excise_model, to_rank1_lora};
    let mut m = Gguf::open(fixture("model.gguf"), Device::Cpu).unwrap().load_model().unwrap();
    let toks = tokens();
    let names = |r: Result<(), rustmlx::Error>, what: &str| {
        let e = r.err().map(|e| e.to_string()).unwrap_or_default();
        assert!(e.contains("Nanbeige"), "{what}: {e:?}");
    };
    names(m.hidden_states_at(&toks, &[0]).map(drop), "hidden_states_at");
    names(m.steerable_layers().map(drop), "steerable_layers");
    let bundle = DirectionBundle { hidden_size: m.config.hidden_size, layers: vec![] };
    names(excise_model(&mut m, &bundle, &ExciseConfig::dense_default(4)).map(drop), "excise_model");
    names(to_rank1_lora(&m, &bundle, &Rank1LoraConfig::default_for(4)).map(drop), "to_rank1_lora");
    assert!(m.adapter_unsupported_arch().is_some_and(|a| a.contains("Nanbeige")));
}

fn fixture_bytes(name: &str) -> Vec<u8> {
    std::fs::read(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures").join(name)).unwrap()
}

/// A synthetic stand-in for the Nanbeige chat template (the same constructs, no vendor text) byte for byte
/// against Python jinja2; the real template gets the same check locally (`tests/real_template_local.rs`).
#[test]
fn template_renders_byte_exact_against_python_jinja2() {
    use rustmlx::json::{self, Json};
    let Json::Object(cases) = json::parse_bytes(&fixture_bytes("nanbeige_template_cases.json")).unwrap() else { panic!("cases are an object") };
    let t = rustmlx::tokenizer::jinja::ChatTemplate::parse(&String::from_utf8(fixture_bytes("nanbeige_chat_template.jinja")).unwrap()).unwrap();
    assert!(cases.len() >= 20);
    for (name, case) in &cases {
        let got = t.render_json(case.get("ctx").unwrap());
        match (case.get("out").and_then(Json::as_str), case.get("error").and_then(Json::as_str)) {
            (Some(want), _) => assert_eq!(got.unwrap(), want, "case {name}"),
            (None, Some(msg)) => assert!(format!("{:?}", got.unwrap_err()).contains(msg), "case {name}"),
            _ => panic!("case {name} has neither out nor error"),
        }
    }
}

/// Ids of the GGUF vocabulary (SentencePiece with `metaspace.prepend_scheme = "first"`) against
/// llama.cpp's tokenizer (ignored; RUSTMLX_NANBEIGE_VOCAB: any Nanbeige4.3 GGUF).
#[test]
#[ignore]
fn gguf_tokenizer_matches_reference_ids() {
    use rustmlx::json::{self, Json};
    let path = std::env::var("RUSTMLX_NANBEIGE_VOCAB").expect("RUSTMLX_NANBEIGE_VOCAB");
    let tok = rustmlx::tokenizer::Tokenizer::from_gguf(&Gguf::open(path, Device::Cpu).unwrap()).unwrap();
    let Json::Object(cases) = json::parse_bytes(&fixture_bytes("nanbeige_tok_cases.json")).unwrap() else { panic!("cases are an object") };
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

/// Building an adapter fails up front, naming the architecture.
#[test]
fn adapters_are_refused_up_front() {
    let _g = serial();
    let m = Gguf::open(fixture("model.gguf"), Device::Cpu).unwrap().load_model().unwrap();
    let e = rustmlx::lora::LoraAdapter::new(&m, rustmlx::lora::LoraConfig::default()).err().map(|e| e.to_string()).unwrap_or_default();
    assert!(e.contains("Nanbeige"), "{e}");
}
