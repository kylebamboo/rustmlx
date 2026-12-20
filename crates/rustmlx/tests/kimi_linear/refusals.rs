//! Kimi-Linear runs on the GLM-5 hybrid decoder, but its refusals name Kimi-Linear.

use super::{fixture, serial};
use rustmlx::gguf::Gguf;
use rustmlx::Device;

#[test]
fn unsupported_edits_name_kimi_linear_not_glm5() {
    let _g = serial();
    use rustmlx::abliterate::{DirectionBundle, ExciseConfig, Rank1LoraConfig, excise_model, to_rank1_lora};
    let mut m = Gguf::open(fixture("model.gguf"), Device::Cpu).unwrap().load_model().unwrap();
    let tokens = [3u32, 17, 5, 4];
    let names_kimi = |r: Result<(), rustmlx::Error>, what: &str| {
        let e = r.err().map(|e| e.to_string()).unwrap_or_default();
        assert!(e.contains("Kimi-Linear") && !e.contains("GLM-5"), "{what}: {e:?}");
    };
    names_kimi(m.hidden_states_at(&tokens, &[0]).map(drop), "hidden_states_at");
    names_kimi(m.forward_tapped(&tokens, &mut m.new_cache(), false, 0).map(drop), "forward_tapped");
    let bundle = DirectionBundle { hidden_size: m.config.hidden_size, layers: vec![] };
    names_kimi(excise_model(&mut m, &bundle, &ExciseConfig::dense_default(4)).map(drop), "excise_model");
    names_kimi(to_rank1_lora(&m, &bundle, &Rank1LoraConfig::default_for(4)).map(drop), "to_rank1_lora");
    assert_eq!(m.adapter_unsupported_arch(), Some("Kimi-Linear"));
}
