//! Loading and configuration: mlx-lm layout, refused variants, partial RoPE defaults, mixed dtypes, malformed configs, no gradient through the recurrence.

use super::*;

/// An mlx-lm conversion stores conv weights as [C, K, 1] and the zero-centred norms already
/// shifted by 1 (rounded to bf16): it loads with the norms applied as stored, and agrees with
/// the HF layout up to that bf16 rounding of 1 + w.
#[test]
pub(crate) fn mlx_converted_layout_loads() {
    let _g = super::serial();
    let dir = synth_model(&HYBRID, 6, "mlx-src");
    let w = Weights::open_dir(&dir, Device::Gpu).unwrap();
    let out = std::env::temp_dir().join(format!("rustmlx-qwen35-{}-mlx", std::process::id()));
    std::fs::create_dir_all(&out).unwrap();
    std::fs::copy(dir.join("config.json"), out.join("config.json")).unwrap();
    let names: Vec<String> = w.names().map(str::to_string).collect();
    let mut arrays = vec![];
    for n in &names {
        let a = w.get(n).unwrap();
        let zc = ["input_layernorm.weight", "post_attention_layernorm.weight", "q_norm.weight", "k_norm.weight"].iter().any(|s| n.ends_with(s)) || n == "model.language_model.norm.weight";
        let a = if n.ends_with("conv1d.weight") {
            a.reshape(&[C, KC]).reshape(&[C, KC, 1])
        } else if zc {
            (&a.astype(Dtype::F32) + &Array::scalar(1.0, Device::Gpu).unwrap()).astype(Dtype::BF16)
        } else {
            a
        };
        arrays.push((n.clone(), a));
    }
    let refs: Vec<(&str, &Array)> = arrays.iter().map(|(n, a)| (n.as_str(), a)).collect();
    rustmlx::safetensors::save(out.join("model.safetensors"), &refs, &[("format", "mlx")]).unwrap();
    let toks = tokens(13, 6);
    let logits = |d: &PathBuf| {
        let m = LlamaModel::load(d, Device::Gpu).unwrap();
        m.forward(&toks, &mut m.new_cache(), false).unwrap().to_vec().unwrap()
    };
    let (hf, mlx) = (logits(&dir), logits(&out));
    for (r, (a, b)) in hf.chunks(V).zip(mlx.chunks(V)).enumerate() {
        let max = a.iter().fold(0.0f32, |m, x| m.max(x.abs()));
        let gap = a.iter().zip(b).fold(0.0f32, |m, (x, y)| m.max((x - y).abs()));
        assert!(gap <= 0.1 * max, "row {r}: gap {gap} vs row max {max}");
    }
}

#[test]
pub(crate) fn unsupported_hybrids_are_refused() {
    let _g = super::serial();
    let base = |mt: &str, kinds: &str, extra: &str| {
        // partial RoPE belongs to the Qwen3.5 configs only (a dense Qwen3 has none; head_dim 4
        // needs 0.5 to give an even rotary dim)
        let prf = if mt.starts_with("qwen3_5") { r#","partial_rotary_factor":0.5"# } else { "" };
        format!(
            r#"{{"text_config":{{"model_type":"{mt}","hidden_size":8,"num_hidden_layers":2,"num_attention_heads":2,"head_dim":4,
            "intermediate_size":8,"vocab_size":8,"rms_norm_eps":1e-6,"rope_parameters":{{"rope_type":"default","rope_theta":1e4{prf}}},
            "layer_types":{kinds},"linear_conv_kernel_dim":4,"linear_key_head_dim":4,"linear_num_key_heads":1,"linear_num_value_heads":1,"linear_value_head_dim":4{extra}}}}}"#
        )
    };
    let parse = |s: String| rustmlx::nn::Config::from_json(&rustmlx::json::parse_bytes(s.as_bytes()).unwrap());
    assert!(parse(base("qwen3_5_text", r#"["linear_attention","full_attention"]"#, "")).unwrap().hybrid.is_some());
    let hyb_moe = parse(base(
        "qwen3_5_moe_text",
        r#"["linear_attention","full_attention"]"#,
        r#","num_experts":4,"num_experts_per_tok":2,"moe_intermediate_size":8"#,
    ))
    .unwrap();
    assert!(hyb_moe.hybrid.is_some() && hyb_moe.moe.is_some());
    // transformers v5 writes layer_types for plain models too: not a hybrid
    assert!(parse(base("qwen3", r#"["full_attention","full_attention"]"#, "")).unwrap().hybrid.is_none());
    // and a dense model's partial RoPE is refused, never silently rotated over the full head
    let dense = base("qwen3", r#"["full_attention","full_attention"]"#, "").replacen(r#"{"text_config":{"#, r#"{"text_config":{"partial_rotary_factor":0.5,"#, 1);
    assert!(matches!(parse(dense), Err(rustmlx::Error::Unsupported(m)) if m.contains("partial RoPE")));
    for (mt, kinds, extra) in [
        ("qwen3_5_moe_text", r#"["linear_attention","full_attention"]"#, r#","num_experts":4,"num_experts_per_tok":2"#),
        ("qwen3_next", r#"["linear_attention","full_attention"]"#, ""),
        ("qwen3", r#"["linear_attention","full_attention"]"#, ""),
        ("qwen3_5_text", r#"["linear_attention","sliding_attention"]"#, ""),
        ("qwen3_5_text", r#"["linear_attention"]"#, ""),
        ("qwen3_5_text", r#"["linear_attention","full_attention"]"#, r#","num_experts":4,"num_experts_per_tok":2"#),
    ] {
        assert!(parse(base(mt, kinds, extra)).is_err(), "{mt} {kinds} {extra} should be refused");
    }
}

/// First-order gradients flow through the recurrence (tests/linear_attention/grad.rs); the VJP node
/// itself has none (second order is refused).
#[test]
pub(crate) fn second_order_gradient_through_the_recurrence_is_refused() {
    let _g = super::serial();
    let x = inputs(GdrDims { b: 1, t: 2, hk: 1, hv: 1, dk: 4, dv: 2 }, 1);
    let q = arr(&x.q, &[1, 2, 1, 4], Device::Cpu);
    let f = |q: &[Array]| -> rustmlx::Result<Array> {
        let (_, y) = Array::try_gated_delta_rule(&q[0], &arr(&x.k, &[1, 2, 1, 4], Device::Cpu), &arr(&x.v, &[1, 2, 1, 2], Device::Cpu), &arr(&x.al, &[1, 2, 1], Device::Cpu), &arr(&x.be, &[1, 2, 1], Device::Cpu), &arr(&x.s, &[1, 1, 2, 4], Device::Cpu))?;
        y.try_sum_axes(&[0, 1, 2, 3], false)
    };
    assert!(rustmlx::grad::grad(f, std::slice::from_ref(&q)).is_ok());
    let dy = arr(&[1.0, -2.0, 0.5, 3.0], &[1, 2, 1, 2], Device::Cpu);
    let ds = arr(&[0.0; 8], &[1, 1, 2, 4], Device::Cpu);
    let f2 = |q: &[Array]| -> rustmlx::Result<Array> {
        let g = rustmlx::linear::grad::gated_delta_rule_vjp(&q[0], &arr(&x.k, &[1, 2, 1, 4], Device::Cpu), &arr(&x.v, &[1, 2, 1, 2], Device::Cpu), &arr(&x.al, &[1, 2, 1], Device::Cpu), &arr(&x.be, &[1, 2, 1], Device::Cpu), &arr(&x.s, &[1, 1, 2, 4], Device::Cpu), &dy, &ds, None)?;
        g[1].try_sum_axes(&[0, 1, 2, 3], false)
    };
    assert!(matches!(rustmlx::grad::grad(f2, &[q]), Err(rustmlx::Error::Unsupported(_))));
}

/// Review finding: a missing `partial_rotary_factor` meant full RoPE (Qwen3.5's default is 0.25),
/// and a null top-level key hid the one in `rope_parameters`. The published 0.8B and 9B configs
/// set it only in `text_config.rope_parameters` (0.25).
#[test]
pub(crate) fn partial_rotary_factor_defaults_to_a_quarter_and_null_is_absent() {
    let _g = super::serial();
    let cfg = |top: &str, rp: &str| {
        let s = format!(
            r#"{{"text_config":{{"model_type":"qwen3_5_text","hidden_size":8,"num_hidden_layers":1,"num_attention_heads":2,"head_dim":16,
            "intermediate_size":8,"vocab_size":8,"rms_norm_eps":1e-6{top},"rope_parameters":{{"rope_type":"default","rope_theta":1e4{rp}}},
            "layer_types":["full_attention"],"linear_conv_kernel_dim":4,"linear_key_head_dim":4,"linear_num_key_heads":1,"linear_num_value_heads":1,"linear_value_head_dim":4}}}}"#
        );
        rustmlx::nn::Config::from_json(&rustmlx::json::parse_bytes(s.as_bytes()).unwrap()).unwrap().hybrid.unwrap().rotary_dim
    };
    assert_eq!(cfg("", ""), 4, "absent: Qwen3.5's 0.25");
    assert_eq!(cfg("", r#","partial_rotary_factor":0.5"#), 8);
    assert_eq!(cfg(r#","partial_rotary_factor":null"#, r#","partial_rotary_factor":0.5"#), 8, "a null top-level key is absent");
    assert_eq!(cfg(r#","partial_rotary_factor":0.75"#, r#","partial_rotary_factor":0.5"#), 12, "the top-level key wins");
    assert_eq!(cfg(r#","partial_rotary_factor":null"#, ""), 4);
}

/// Review finding: the hybrid loader truncated `head_dim * factor` itself; it now shares the
/// dense loader's validator (`rope::rotary_dim`), so a non-integer (or odd) rotary dim is a load
/// error, not a silently truncated rotation.
#[test]
pub(crate) fn hybrid_rotary_dims_use_the_shared_validator() {
    let _g = super::serial();
    let parse = |prf: &str| {
        let s = format!(
            r#"{{"text_config":{{"model_type":"qwen3_5_text","hidden_size":8,"num_hidden_layers":1,"num_attention_heads":2,"head_dim":16,
            "intermediate_size":8,"vocab_size":8,"rms_norm_eps":1e-6,"rope_parameters":{{"rope_type":"default","rope_theta":1e4,"partial_rotary_factor":{prf}}},
            "layer_types":["full_attention"],"linear_conv_kernel_dim":4,"linear_key_head_dim":4,"linear_num_key_heads":1,"linear_num_value_heads":1,"linear_value_head_dim":4}}}}"#
        );
        rustmlx::nn::Config::from_json(&rustmlx::json::parse_bytes(s.as_bytes()).unwrap()).map(|c| c.hybrid.unwrap().rotary_dim)
    };
    assert_eq!(parse("0.25").unwrap(), 4);
    for bad in ["0.3", "0.1875", "\"x\""] {
        assert!(matches!(parse(bad), Err(rustmlx::Error::Format(_))), "partial_rotary_factor {bad} (16 dims): a format error");
    }
}

/// Review finding: the gated RMSNorm's ones vector took the conv weight's dtype, so a checkpoint
/// with an f32 conv weight and bf16 activations failed at forward. The conv widens its weights
/// to f32 anyway, so the same values stored in f32 give the same bits.
#[test]
pub(crate) fn mixed_dtype_conv_weight_gives_the_same_bits() {
    let _g = super::serial();
    let dir = synth_model(&HYBRID, 11, "mixed-src");
    let w = Weights::open_dir(&dir, Device::Gpu).unwrap();
    let out = std::env::temp_dir().join(format!("rustmlx-qwen35-{}-mixed", std::process::id()));
    std::fs::create_dir_all(&out).unwrap();
    std::fs::copy(dir.join("config.json"), out.join("config.json")).unwrap();
    let arrays: Vec<(String, Array)> = w
        .names()
        .map(|n| {
            let a = w.get(n).unwrap();
            (n.to_string(), if n.ends_with("conv1d.weight") { a.astype(Dtype::F32) } else { a })
        })
        .collect();
    let refs: Vec<(&str, &Array)> = arrays.iter().map(|(n, a)| (n.as_str(), a)).collect();
    rustmlx::safetensors::save(out.join("model.safetensors"), &refs, &[("format", "pt")]).unwrap();
    let toks = tokens(11, 4);
    let logits = |d: &PathBuf| all_logits(&LlamaModel::load(d, Device::Gpu).unwrap(), &toks);
    assert!(logits(&dir) == logits(&out), "f32 conv weights with bf16 activations");
}

/// Review finding: `from_weights` indexed `layer_types[i]` (a panic on a short list) and a zero
/// conv kernel underflowed `kernel - 1` (a debug panic). Both are format errors now.
#[test]
pub(crate) fn malformed_hybrid_configs_are_errors_not_panics() {
    let _g = super::serial();
    let dir = synth_model(&HYBRID, 12, "malformed");
    let w = Weights::open_dir(&dir, Device::Cpu).unwrap();
    let base = rustmlx::nn::Config::from_json(&rustmlx::json::parse_bytes(&std::fs::read(dir.join("config.json")).unwrap()).unwrap()).unwrap();
    let mut short = base.clone();
    short.hybrid.as_mut().unwrap().layer_types.truncate(3);
    assert!(matches!(LlamaModel::from_weights(short, &w, Device::Cpu), Err(rustmlx::Error::Format(_))));
    let mut zero = base.clone();
    zero.hybrid.as_mut().unwrap().linear.conv_kernel = 0;
    assert!(matches!(LlamaModel::from_weights(zero, &w, Device::Cpu), Err(rustmlx::Error::Format(_))));
}

/// The partial RoPE factor resolves as: the config's value if present (null = absent), else
/// `rope::DEFAULT_PARTIAL_FACTORS` for its `model_type`, else a config error naming the type.
#[test]
pub(crate) fn partial_factor_resolution_uses_the_table() {
    let _g = super::serial();
    use rustmlx::rope::{default_partial_factor, resolve_partial_factor};
    let j = |s: &str| rustmlx::json::parse_bytes(s.as_bytes()).unwrap();
    assert_eq!(default_partial_factor("qwen3_5_text"), Some(0.25));
    assert_eq!(default_partial_factor("qwen3"), Some(1.0));
    assert_eq!(default_partial_factor("gemma"), None);
    // missing -> the table
    assert_eq!(resolve_partial_factor(&j(r#"{"model_type":"qwen3_5_text"}"#)).unwrap(), 0.25);
    assert_eq!(resolve_partial_factor(&j(r#"{"model_type":"llama","partial_rotary_factor":null}"#)).unwrap(), 1.0);
    // unknown type, missing key -> an error naming it
    for c in [r#"{"model_type":"gemma"}"#, "{}"] {
        let e = resolve_partial_factor(&j(c)).unwrap_err();
        assert!(matches!(&e, rustmlx::Error::Format(m) if m.contains("model_type")), "{c}: {e}");
    }
    assert!(format!("{}", resolve_partial_factor(&j(r#"{"model_type":"gemma"}"#)).unwrap_err()).contains("gemma"));
    // an explicit value wins, also over the table and for an unknown type
    assert_eq!(resolve_partial_factor(&j(r#"{"model_type":"qwen3_5_text","rope_parameters":{"partial_rotary_factor":0.5}}"#)).unwrap(), 0.5);
    assert_eq!(resolve_partial_factor(&j(r#"{"model_type":"gemma","partial_rotary_factor":1.0}"#)).unwrap(), 1.0);
    // through the dense loader: an unknown type without the key is refused at load
    let dense = |mt: &str| {
        let s = format!(r#"{{"model_type":"{mt}","hidden_size":64,"num_hidden_layers":1,"num_attention_heads":4,"head_dim":32,"intermediate_size":8,"vocab_size":8,"rms_norm_eps":1e-6,"rope_theta":1e4}}"#);
        rustmlx::nn::Config::from_json(&j(&s))
    };
    assert!(dense("qwen3").is_ok() && dense("llama").is_ok());
    assert!(matches!(dense("gemma"), Err(rustmlx::Error::Format(_))));
}

/// Review finding: `Config::from_json` read `model_type` only from `text_config`, so a wrapper
/// config naming its type at the top level (`{"model_type":"qwen3_vl","text_config":{...}}`)
/// failed the partial-RoPE check (and a Qwen3-VL-MoE one lost its `norm_topk_prob` default).
/// The root's type now applies when the text config has none; the text config's own wins; a
/// config with neither, or an unknown type, and no factor is refused first, by name.
#[test]
pub(crate) fn wrapper_configs_take_the_root_model_type() {
    let _g = super::serial();
    let j = |s: &str| rustmlx::json::parse_bytes(s.as_bytes()).unwrap();
    let dense = r#""hidden_size":64,"num_hidden_layers":4,"num_attention_heads":4,"head_dim":32,"intermediate_size":8,"vocab_size":8,"rms_norm_eps":1e-6,"rope_theta":1e4"#;
    let load = |root: &str, text: &str| rustmlx::nn::Config::from_json(&j(&format!(r#"{{{root}"text_config":{{{text}{dense}}}}}"#)));
    // dense VL wrapper: loads with full RoPE
    assert!(load(r#""model_type":"qwen3_vl","#, "").is_ok());
    // MoE VL wrapper: the type's norm_topk_prob default (true) applies
    let moe = r#""num_experts":4,"num_experts_per_tok":2,"moe_intermediate_size":8,"#;
    assert!(load(r#""model_type":"qwen3_vl_moe","#, moe).unwrap().moe.unwrap().norm_topk_prob);
    assert!(!load(r#""model_type":"qwen3_vl_moe","#, &format!(r#""model_type":"qwen3_moe",{moe}"#)).unwrap().moe.unwrap().norm_topk_prob, "text type wins");
    // hybrid wrapper: the qwen3_5 default factor (0.25) and its layer_types
    let hybrid = r#""layer_types":["linear_attention","linear_attention","linear_attention","full_attention"],"linear_conv_kernel_dim":4,
        "linear_key_head_dim":8,"linear_num_key_heads":2,"linear_num_value_heads":2,"linear_value_head_dim":8,"#;
    assert_eq!(load(r#""model_type":"qwen3_5","#, hybrid).unwrap().hybrid.unwrap().rotary_dim, 8);
    // neither, or unknown, without a factor: refused by name; with a factor: loads
    let err = |r: rustmlx::Result<rustmlx::nn::Config>| format!("{}", r.err().unwrap());
    assert!(err(load("", "")).contains("no model_type"));
    assert!(err(load(r#""model_type":"gemma3","#, "")).contains("\"gemma3\""));
    assert!(err(load(r#""model_type":"qwen3_vl","#, r#""model_type":"gemma3","#)).contains("\"gemma3\""));
    assert!(load(r#""model_type":"gemma3","#, r#""partial_rotary_factor":1.0,"#).is_ok());
}

/// Every real config.json named by the env vars loads, also as a wrapper whose text config lost
/// its `model_type` (the root's then applies):
/// `RUSTMLX_MODEL_DIR=.. RUSTMLX_QWEN35_DIR=.. RUSTMLX_MOE_DIR=.. cargo test --release -p rustmlx --test linear_attention -- --ignored real_configs`
#[test]
#[ignore]
pub(crate) fn real_configs_load() {
    let _g = super::serial();
    let mut n = 0;
    for var in ["RUSTMLX_MODEL_DIR", "RUSTMLX_QWEN35_DIR", "RUSTMLX_MOE_DIR", "RUSTMLX_HF_DIR"] {
        let Ok(dir) = std::env::var(var) else { continue };
        let text = std::fs::read_to_string(PathBuf::from(dir).join("config.json")).unwrap();
        let root = rustmlx::json::parse(&text).unwrap();
        let want = format!("{:?}", rustmlx::nn::Config::from_json(&root).unwrap_or_else(|e| panic!("{var}: {e}")));
        if let rustmlx::json::Json::Object(kv) = &root
            && let Some(rustmlx::json::Json::Object(t)) = root.get("text_config")
        {
            let t: Vec<_> = t.iter().filter(|(k, _)| k != "model_type").cloned().collect();
            let kv: Vec<_> = kv.iter().map(|(k, v)| (k.clone(), if k == "text_config" { rustmlx::json::Json::Object(t.clone()) } else { v.clone() })).collect();
            let got = rustmlx::nn::Config::from_json(&rustmlx::json::Json::Object(kv)).unwrap_or_else(|e| panic!("{var} without text model_type: {e}"));
            assert_eq!(format!("{got:?}"), want, "{var}: the root model_type gives the same config");
        }
        n += 1;
    }
    assert!(n > 0, "set at least one of the env vars");
}
