use super::*;
use super::names::re_quant_type;
use super::yaml::{inline, plain};

#[test]
fn titles_and_size_labels() {
    assert_eq!(id_to_title("tiny-qwen3"), "Tiny Qwen3");
    assert_eq!(id_to_title("Qwen3-0.6B"), "Qwen3 0.6B");
    assert_eq!(id_to_title("my-model-v1.2"), "My Model v1.2");
    assert_eq!(id_to_title("synthetic"), "Synthetic");
    assert_eq!(id_to_title("qwen3b-x"), "Qwen3B X");
    assert_eq!(size_label(596_049_920), "596M");
    assert_eq!(size_label(1_234_000), "1.2M");
    assert_eq!(size_label(8_030_261_248), "8.0B");
    assert_eq!(size_label(70_553_706_496), "71B");
    assert_eq!(size_label(450_000), "450K");
}

#[test]
fn components() {
    let c = model_id_components("Qwen/Qwen3-0.6B-Instruct-v2", 600_000_000);
    assert_eq!(c.org.as_deref(), Some("Qwen"));
    assert_eq!(c.basename.as_deref(), Some("Qwen3"));
    assert_eq!(c.size_label.as_deref(), Some("0.6B"));
    assert_eq!(c.finetune.as_deref(), Some("Instruct"));
    assert_eq!(c.version.as_deref(), Some("v2"));
    // a size far from the parameter count is a context length: a finetune, lower-cased
    let c = model_id_components("llama-7b-32k", 7_000_000_000);
    assert_eq!((c.size_label.as_deref(), c.finetune.as_deref()), (Some("7B"), Some("32k")));
    assert_eq!(model_id_components("bloom-7b1", 0).size_label.as_deref(), Some("7.1B"));
    assert_eq!(model_id_components("synthetic", 10).basename, None);
    assert!(re_quant_type("Q4_K_M") && re_quant_type("bf16") && !re_quant_type("iq4_xs"));
    assert_eq!(py_path_name(Path::new(".")), "");
    assert_eq!(py_path_name(Path::new("a/b/.")), "b");
    assert_eq!(py_path_name(Path::new("a/..")), "..");
}

#[test]
fn yaml_scalars() {
    for s in ["1", "-1", "0x1f", "0b10", "017", "1_000", "1:30", "1.5", "1.", ".5", "1e3x", "1.0e+3", ".inf", "-.Inf", ".nan", "yes", "Off"] {
        let want = s != "1e3x";
        assert_eq!(plain(s) == Yaml::NonStr, want, "{s}");
    }
    for s in ["0.6B", "apache-2.0", "llama3.1", "v1", "1e3", "-.nan", "+.5", "08", "1:60", "text-generation"] {
        assert_eq!(plain(s), Yaml::Str(s.into()), "{s}");
    }
    assert_eq!(plain("~"), Yaml::Null);
    assert!(matches!(plain("2024-01-02"), Yaml::Unsupported(_)));
}

#[test]
fn front_matter() {
    let card = "---\nlicense: apache-2.0\nlanguage:\n- en\n- no\ntags: [a, 'b c', \"d\"]\nbase_model:\n  - Qwen/Qwen3-0.6B-Base\nwidget:\n  - text: hi\n    x: y\nextra: >-\n  long\n  text\nname: # comment\n---\n# Title\n";
    let f = parse_front_matter(card).unwrap();
    let get = |k: &str| card_get(&f, k).cloned();
    assert_eq!(get("license"), Some(Yaml::Str("apache-2.0".into())));
    assert_eq!(get("language"), Some(Yaml::List(vec![Yaml::Str("en".into()), Yaml::Str("no".into())])));
    assert_eq!(get("tags"), Some(Yaml::List(vec![Yaml::Str("a".into()), Yaml::Str("b c".into()), Yaml::Str("d".into())])));
    assert_eq!(get("base_model"), Some(Yaml::List(vec![Yaml::Str("Qwen/Qwen3-0.6B-Base".into())])));
    assert!(matches!(get("widget"), Some(Yaml::Unsupported(_))));
    assert!(matches!(get("extra"), Some(Yaml::Unsupported(_))));
    assert_eq!(get("name"), Some(Yaml::Null));
    assert!(parse_front_matter("no front matter\n---\n").unwrap().is_empty());
    assert!(parse_front_matter("---\n- a\n---\n").unwrap().is_empty());
    assert!(parse_front_matter("---\n  indented: x\n---\n").is_err());
    // a plain scalar on the next line(s) is a string (folded), not a mapping
    let f = parse_front_matter("---\nbase_model:\n  Qwen/Qwen3-0.6B\ntags:\n  a\n  b\n\n  c\nx:\n  k: v\n---\n").unwrap();
    assert_eq!(card_get(&f, "base_model"), Some(&Yaml::Str("Qwen/Qwen3-0.6B".into())));
    assert_eq!(card_get(&f, "tags"), Some(&Yaml::Str("a b\nc".into())));
    assert_eq!(card_get(&f, "x"), Some(&Yaml::Map));
}

/// Every case of `tests/fixtures/hf_metadata_cases.json` (gguf-py's `Metadata.load` and
/// `set_gguf_meta_model`, scripts/gen_hf_metadata_fixtures.py): the same keys, values and
/// order, or a refusal where the converter fails or the card is outside our YAML subset.
#[test]
fn agrees_with_gguf_py() {
    let fx = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/hf_metadata_cases.json");
    let fx = crate::json::parse_bytes(&std::fs::read(fx).unwrap()).unwrap();
    let root = std::env::temp_dir().join(format!("rustmlx-hfmeta-{}", std::process::id()));
    let (mut same, mut refused) = (0, 0);
    for (n, c) in fx.get("cases").unwrap().as_array().unwrap().iter().enumerate() {
        let s = |k: &str| c.get(k).and_then(Json::as_str);
        let dir = root.join(n.to_string()).join(s("dir").unwrap());
        std::fs::create_dir_all(&dir).unwrap();
        let cfg = match s("name_or_path") {
            Some(p) => format!("{{\"_name_or_path\": {}}}", Json::String(p.into()).to_json()),
            None => "{}".into(),
        };
        std::fs::write(dir.join("config.json"), &cfg).unwrap();
        if let Some(r) = s("readme") {
            std::fs::write(dir.join("README.md"), r).unwrap();
        }
        let cfg = crate::json::parse(&cfg).unwrap();
        let ours = name_metadata(&dir, &cfg, s("model_name"), c.get("total").unwrap().as_u64().unwrap());
        let what = format!("case {n}: {:?} {:?} {:?}", s("dir"), s("name_or_path"), s("readme_key"));
        let Some(keys) = c.get("keys") else {
            assert!(ours.is_err(), "{what}: the converter fails ({:?}), we wrote {ours:?}", s("error"));
            refused += 1;
            continue;
        };
        if c.get("refuse").and_then(Json::as_bool) == Some(true) {
            assert!(ours.is_err(), "{what}: expected a refusal, got {ours:?}");
            refused += 1;
            continue;
        }
        let ours = ours.unwrap_or_else(|e| panic!("{what}: {e}"));
        let want: Vec<(String, Value)> = keys
            .as_array()
            .unwrap()
            .iter()
            .map(|k| {
                let k = k.as_array().unwrap();
                let v = match k[1].as_str().unwrap() {
                    "str" => Value::String(k[2].as_str().unwrap().into()),
                    "u32" => Value::U32(k[2].as_u64().unwrap() as u32),
                    "strs" => Value::Array(ArrayValue::String(k[2].as_array().unwrap().iter().map(|x| x.as_str().unwrap().to_string()).collect())),
                    t => panic!("{what}: type {t}"),
                };
                (k[0].as_str().unwrap().to_string(), v)
            })
            .collect();
        assert_eq!(ours, want, "{what}");
        same += 1;
    }
    let _ = std::fs::remove_dir_all(&root);
    for sc in fx.get("scalars").unwrap().as_array().unwrap() {
        let sc = sc.as_array().unwrap();
        let (text, ty) = (sc[0].as_str().unwrap(), sc[1].as_str().unwrap());
        let ours = inline(text);
        match ty {
            "str" => assert_eq!(ours, Yaml::Str(sc[2].as_str().unwrap().into()), "{text:?}"),
            "NoneType" => assert_eq!(ours, Yaml::Null, "{text:?}"),
            "error" => assert!(matches!(ours, Yaml::Unsupported(_)), "{text:?}"),
            _ => assert_eq!(ours, Yaml::NonStr, "{text:?} ({ty})"),
        }
    }
    println!("{same} cases identical to gguf-py, {refused} refused");
    assert!(same > 200 && refused >= 10, "{same} identical, {refused} refused");
}
