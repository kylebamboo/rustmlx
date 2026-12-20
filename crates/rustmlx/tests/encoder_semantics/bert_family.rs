//! Jina-BERT v2 and NeoBERT against host references written from their published model code,
//! and the `nomic_bert` activation gate.

use crate::host::{M, Tensors, assert_close, attention, gelu_erf, layer_norm, linear, mat, rms_norm, rope, silu, temp_dir};
use rustmlx::bert::{BertArch, BertConfig, BertModel};
use rustmlx::{Device, Error};

/// Jina-BERT v2 (`JinaBertGLUMLP`): `gated_layers` is `[2 * I, D]`; the FIRST half is activated
/// (`act(h[:, :, :I]) * h[:, :, I:]`), attention carries the symmetric ALiBi bias.
#[test]
fn jina_v2_matches_reference_glu_order_and_alibi() {
    let (v, d, h, inter) = (16, 16, 4, 24);
    let hd = d / h;
    let dir = temp_dir("jina");
    std::fs::write(
        dir.join("config.json"),
        format!(
            r#"{{"model_type": "bert", "position_embedding_type": "alibi", "feed_forward_type": "geglu",
                "hidden_size": {d}, "num_hidden_layers": 1, "num_attention_heads": {h},
                "intermediate_size": {inter}, "vocab_size": {v}, "type_vocab_size": 2,
                "layer_norm_eps": 1e-12, "hidden_act": "gelu"}}"#
        ),
    )
    .unwrap();
    let mut t = Tensors::default();
    let we = t.push("embeddings.word_embeddings.weight", &[v, d], 1, 0.5);
    let tte = t.push("embeddings.token_type_embeddings.weight", &[2, d], 2, 0.2);
    let eln_w = t.push("embeddings.LayerNorm.weight", &[d], 3, 1.0);
    let eln_b = t.push("embeddings.LayerNorm.bias", &[d], 4, 0.05);
    let lp = "encoder.layer.0";
    let mut p = |n: &str, s: &[usize], seed: u64, sc: f32| t.push(&format!("{lp}.{n}"), s, seed, sc);
    let (wq, bq) = (p("attention.self.query.weight", &[d, d], 10, 0.4), p("attention.self.query.bias", &[d], 11, 0.05));
    let (wk, bk) = (p("attention.self.key.weight", &[d, d], 12, 0.4), p("attention.self.key.bias", &[d], 13, 0.05));
    let (wv, bv) = (p("attention.self.value.weight", &[d, d], 14, 0.4), p("attention.self.value.bias", &[d], 15, 0.05));
    let (wo, bo) = (p("attention.output.dense.weight", &[d, d], 16, 0.4), p("attention.output.dense.bias", &[d], 17, 0.05));
    let (ln1_w, ln1_b) = (p("attention.output.LayerNorm.weight", &[d], 18, 1.0), p("attention.output.LayerNorm.bias", &[d], 19, 0.05));
    let wg = p("mlp.gated_layers.weight", &[2 * inter, d], 20, 0.6);
    let (w2, b2) = (p("mlp.wo.weight", &[d, inter], 21, 0.4), p("mlp.wo.bias", &[d], 22, 0.05));
    let (ln2_w, ln2_b) = (p("mlp.layernorm.weight", &[d], 23, 1.0), p("mlp.layernorm.bias", &[d], 24, 0.05));
    t.save(&dir);

    let toks = [1u32, 3, 5, 7, 9, 2];
    let tn = toks.len();
    let mut x = mat(&we, v, d).rows_of(&toks).add_row(&tte[..d]);
    x = layer_norm(&x, &eln_w, &eln_b, 1e-12);
    let (q, k, vv) = (linear(&x, &wq, d, Some(&bq)), linear(&x, &wk, d, Some(&bk)), linear(&x, &wv, d, Some(&bv)));
    // Press et al. slopes for 4 heads: 2^(-8 * (h + 1) / 4)
    let slope = |hh: usize| 2f64.powf(-8.0 * (hh as f64 + 1.0) / h as f64);
    let a = attention(&q, &k, &vv, h, hd, 1.0 / (hd as f64).sqrt(), |hh, i, j| -slope(hh) * i.abs_diff(j) as f64);
    let u = layer_norm(&x.add(&linear(&a, &wo, d, Some(&bo))), &ln1_w, &ln1_b, 1e-12);
    let g = linear(&u, &wg, 2 * inter, None);
    let act = g.cols(0, inter).map2(&g.cols(inter, 2 * inter), |gate, up| gelu_erf(gate) * up);
    let want = layer_norm(&u.add(&linear(&act, &w2, d, Some(&b2))), &ln2_w, &ln2_b, 1e-12);
    assert_eq!(want.r, tn);

    let m = BertModel::load(&dir, Device::Cpu).unwrap();
    assert_eq!(m.config.arch, BertArch::JinaBertV2);
    assert_close(&m.forward(&toks).unwrap(), &want, 2e-5, "jina-v2 vs reference");
    let _ = std::fs::remove_dir_all(&dir);
}

/// NeoBERT `EncoderBlock`: `qkv(x).view(B, T, H, 3 * hd).chunk(3, -1)` (per-head q|k|v rows),
/// `apply_rotary_emb` on adjacent pairs (`view_as_complex`), xformers `SwiGLU` (`w12` = `[w1; w2]`,
/// `silu(w1 x) * (w2 x)`, then `w3`), pre-RMSNorm, final `layer_norm`.
fn neobert_case(fused_ffn: bool, lm_head_prefix: bool) {
    let (v, d, h, ff) = (16, 16, 4, 8);
    let hd = d / h;
    let dir = temp_dir("neobert");
    std::fs::write(
        dir.join("config.json"),
        format!(
            r#"{{"model_type": "neobert", "hidden_size": {d}, "num_hidden_layers": 1, "num_attention_heads": {h},
                "intermediate_size": 12, "vocab_size": {v}, "max_length": 64, "norm_eps": 1e-5}}"#
        ),
    )
    .unwrap();
    let pre = if lm_head_prefix { "model." } else { "" };
    let mut t = Tensors::default();
    let we = t.push(&format!("{pre}encoder.weight"), &[v, d], 1, 0.6);
    let lp = format!("{pre}transformer_encoder.0");
    let wqkv = t.push(&format!("{lp}.qkv.weight"), &[3 * d, d], 2, 0.5);
    let wo = t.push(&format!("{lp}.wo.weight"), &[d, d], 3, 0.4);
    let an = t.push(&format!("{lp}.attention_norm.weight"), &[d], 4, 1.0);
    let fnw = t.push(&format!("{lp}.ffn_norm.weight"), &[d], 5, 1.0);
    let (w1, w2) = (crate::host::det_f32(ff * d, 6, 0.5), crate::host::det_f32(ff * d, 7, 0.5));
    if fused_ffn {
        t.put(&format!("{lp}.ffn.w12.weight"), &[2 * ff, d], [w1.clone(), w2.clone()].concat());
    } else {
        t.put(&format!("{lp}.ffn.w1.weight"), &[ff, d], w1.clone());
        t.put(&format!("{lp}.ffn.w2.weight"), &[ff, d], w2.clone());
    }
    let w3 = t.push(&format!("{lp}.ffn.w3.weight"), &[d, ff], 8, 0.4);
    let fin = t.push(&format!("{pre}layer_norm.weight"), &[d], 9, 1.0);
    if lm_head_prefix {
        t.push("decoder.weight", &[v, d], 10, 0.1);
    }
    t.save(&dir);

    let toks = [2u32, 4, 6, 8, 10, 12, 14];
    let x = mat(&we, v, d).rows_of(&toks);
    let hx = rms_norm(&x, &an, 1e-5);
    let qkv = linear(&hx, &wqkv, 3 * d, None);
    let mut q = M::zeros(toks.len(), d);
    let mut k = M::zeros(toks.len(), d);
    let mut vv = M::zeros(toks.len(), d);
    for tt in 0..toks.len() {
        for hh in 0..h {
            for e in 0..hd {
                let base = hh * 3 * hd + e;
                q.d[tt * d + hh * hd + e] = qkv.at(tt, base);
                k.d[tt * d + hh * hd + e] = qkv.at(tt, base + hd);
                vv.d[tt * d + hh * hd + e] = qkv.at(tt, base + 2 * hd);
            }
        }
    }
    let (q, k) = (rope(&q, h, hd, 10_000.0, true), rope(&k, h, hd, 10_000.0, true));
    let a = attention(&q, &k, &vv, h, hd, 1.0 / (hd as f64).sqrt(), |_, _, _| 0.0);
    let x = x.add(&linear(&a, &wo, d, None));
    let f = rms_norm(&x, &fnw, 1e-5);
    let act = linear(&f, &w1, ff, None).map2(&linear(&f, &w2, ff, None), |g, u| silu(g) * u);
    let want = rms_norm(&x.add(&linear(&act, &w3, d, None)), &fin, 1e-5);

    let m = BertModel::load(&dir, Device::Cpu).unwrap();
    assert_eq!(m.config.arch, BertArch::NeoBert);
    let ctx = format!("neobert (fused w12 = {fused_ffn}, model. prefix = {lm_head_prefix}) vs reference");
    assert_close(&m.forward(&toks).unwrap(), &want, 2e-5, &ctx);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn neobert_matches_reference_fused_ffn() {
    neobert_case(true, false);
}

#[test]
fn neobert_matches_reference_unfused_ffn() {
    neobert_case(false, false);
}

#[test]
fn neobert_lm_head_checkpoint_layout_loads() {
    neobert_case(true, true);
}

/// `nomic_bert` is a gated SiLU MLP (`fc12` gate, `fc11` up); any other activation is refused
/// rather than silently run as SwiGLU.
#[test]
fn nomic_bert_refuses_non_swiglu_activation() {
    let cfg = |act: &str| {
        rustmlx::json::parse_bytes(
            format!(
                r#"{{"model_type": "nomic_bert", "n_embd": 16, "n_layer": 1, "n_head": 4, "vocab_size": 16,
                    "activation_function": "{act}"}}"#
            )
            .as_bytes(),
        )
        .unwrap()
    };
    for ok in ["swiglu", "silu", "gated-silu"] {
        assert!(BertConfig::from_json(&cfg(ok)).is_ok(), "{ok} must load");
    }
    for bad in ["geglu", "gelu", "relu"] {
        match BertConfig::from_json(&cfg(bad)) {
            Err(Error::Unsupported(m)) => assert!(m.contains(bad), "{m}"),
            other => panic!("activation {bad:?} must be refused, got {:?}", other.map(|c| c.arch)),
        }
    }
}
