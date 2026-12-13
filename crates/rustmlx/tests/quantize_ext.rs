//! Integration tests for extended GGUF quantisers (`Q4_0`, `Q5_1`, `Q3_K`, `Q3_K_S`, `Q3_K_M`,
//! `Q5_K_S`, `Q5_K_M`), MoE & hybrid K-quant mixing + 3-D imatrix (`docs/FP_CONTRACT_GGUF_QUANT_EXT.md`),
//! `SparseMoe::load` transformers v5 fused 3-D `experts.gate_up_proj` layout, and `hf_to_gguf`
//! lossless round-trips on `Qwen2Moe`, `Qwen3Moe`, `Qwen35` (`Hk < Hv`), and `Qwen35Moe`.

#![allow(clippy::unwrap_used)]

use rustmlx::gguf::{ArrayValue, GgmlType, Gguf, Value};
use rustmlx::gguf_quantize::{QuantImatrix, QuantType, QuantizeOptions, plan, quantize_gguf};
use rustmlx::gguf_write::{GgufWriter, TensorSpec};
use rustmlx::hf_to_gguf::{ConvertOptions, HfArch, convert_hf_dir, lossless_outtype};
use rustmlx::imatrix::{Imatrix, ImatrixEntry, ImatrixFormat};
use rustmlx::json;
use rustmlx::nn::{Config, LlamaModel, Weights};
use rustmlx::{Array, Device, Dtype};
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.max(1))
    }
    fn f32(&mut self, lo: f32, hi: f32) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        let u = ((self.0 >> 40) as u32) as f32 / ((1u32 << 24) as f32);
        lo + u * (hi - lo)
    }
    fn vec(&mut self, n: usize, lo: f32, hi: f32) -> Vec<f32> {
        (0..n).map(|_| self.f32(lo, hi)).collect()
    }
}

fn tmp(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("rustmlx-qext-{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d.join(name)
}

fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

fn write_qwen_tokenizer(dir: &Path) {
    let mut t = json::parse_bytes(&std::fs::read(fixtures().join("tokenizer_qwen.json")).unwrap()).unwrap();
    if let json::Json::Object(o) = &mut t
        && let Some((_, json::Json::Array(added))) = o.iter_mut().find(|(k, _)| k == "added_tokens")
    {
        added.retain(|a| a.get("content").and_then(json::Json::as_str) != Some("é"));
    }
    std::fs::write(dir.join("tokenizer.json"), t.to_json()).unwrap();
    std::fs::write(
        dir.join("tokenizer_config.json"),
        r#"{"add_bos_token": false, "bos_token": null, "eos_token": "<|im_end|>", "pad_token": "<|endoftext|>", "clean_up_tokenization_spaces": false}"#,
    )
    .unwrap();
}

#[test]
fn new_quant_types_fallbacks_and_moe_mixing_rules() {
    // 1. Verify row-length 288 fallbacks: Q5_K -> Q5_1, Q3_K -> Q4_0
    let md_dense = vec![
        ("general.architecture".to_string(), Value::String("qwen3".into())),
        ("qwen3.block_count".into(), Value::U32(4)),
        ("qwen3.context_length".into(), Value::U32(512)),
        ("qwen3.embedding_length".into(), Value::U32(256)),
        ("qwen3.feed_forward_length".into(), Value::U32(288)),
        ("qwen3.attention.head_count".into(), Value::U32(4)),
        ("qwen3.attention.head_count_kv".into(), Value::U32(2)),
        ("qwen3.rope.freq_base".into(), Value::F32(10000.0)),
        ("qwen3.attention.layer_norm_rms_epsilon".into(), Value::F32(1e-6)),
        ("general.file_type".into(), Value::U32(0)),
        ("tokenizer.ggml.model".into(), Value::String("gpt2".into())),
    ];
    let mut rng = Rng::new(11);
    let specs = vec![
        TensorSpec { name: "token_embd.weight".into(), ty: GgmlType::F32, dims: vec![256, 32] },
        TensorSpec { name: "output_norm.weight".into(), ty: GgmlType::F32, dims: vec![256] },
        TensorSpec { name: "blk.0.attn_q.weight".into(), ty: GgmlType::F32, dims: vec![288, 2] },
        TensorSpec { name: "blk.0.attn_v.weight".into(), ty: GgmlType::F32, dims: vec![256, 2] },
        TensorSpec { name: "blk.2.attn_v.weight".into(), ty: GgmlType::F32, dims: vec![256, 2] },
        TensorSpec { name: "blk.0.attn_output.weight".into(), ty: GgmlType::F32, dims: vec![256, 2] },
        TensorSpec { name: "blk.0.ffn_down.weight".into(), ty: GgmlType::F32, dims: vec![288, 2] },
        TensorSpec { name: "blk.1.ffn_down.weight".into(), ty: GgmlType::F32, dims: vec![256, 2] },
    ];
    let src_fb = tmp("fb-ext.gguf");
    {
        let mut f = std::fs::File::create(&src_fb).unwrap();
        let mut w = GgufWriter::new(&mut f, &md_dense, specs.clone()).unwrap();
        for s in &specs {
            let n: usize = s.dims.iter().product();
            let b: Vec<u8> = rng.vec(n, -0.5, 0.5).into_iter().flat_map(f32::to_le_bytes).collect();
            w.write_tensor(&b).unwrap();
        }
        w.finish().unwrap();
    }
    let g = Gguf::open(&src_fb, Device::Cpu).unwrap();
    let idx = |name: &str| g.tensors().iter().position(|t| t.name == name).unwrap();

    // Q5_K pure: 288-col attn_q falls back to Q5_1
    let p5p = plan(&g, QuantType::Q5K).unwrap();
    assert_eq!(p5p[idx("blk.0.attn_q.weight")], GgmlType::Q5_1);
    assert_eq!(p5p[idx("blk.1.ffn_down.weight")], GgmlType::Q5_K);

    // Q3_K pure: 288-col attn_q falls back to Q4_0
    let p3p = plan(&g, QuantType::Q3K).unwrap();
    assert_eq!(p3p[idx("blk.0.attn_q.weight")], GgmlType::Q4_0);
    assert_eq!(p3p[idx("blk.1.ffn_down.weight")], GgmlType::Q3_K);

    // Q3_K_M: tied token_embd -> Q6_K, attn_v[0] -> Q5_K, attn_output -> Q4_K, ffn_down[1] (1 >= 4/16=0) -> Q4_K
    let p3m = plan(&g, QuantType::Q3KM).unwrap();
    assert_eq!(p3m[idx("token_embd.weight")], GgmlType::Q6_K);
    assert_eq!(p3m[idx("blk.0.attn_v.weight")], GgmlType::Q5_K);
    assert_eq!(p3m[idx("blk.0.attn_output.weight")], GgmlType::Q4_K);
    assert_eq!(p3m[idx("blk.1.ffn_down.weight")], GgmlType::Q4_K);

    // Q5_K_S: tied token_embd -> Q6_K, attn_v / ffn_down stay Q5_K (or Q5_1 fallback)
    let p5s = plan(&g, QuantType::Q5KS).unwrap();
    assert_eq!(p5s[idx("token_embd.weight")], GgmlType::Q6_K);
    assert_eq!(p5s[idx("blk.0.attn_v.weight")], GgmlType::Q5_K);
    assert_eq!(p5s[idx("blk.1.ffn_down.weight")], GgmlType::Q5_K);

    // 2. Verify MoE L=20 (qwen2moe with both ffn_down_exps & ffn_down_shexp) + E=8 Mixtral rule
    for (n_exp, mixtral_rule) in [(4u32, false), (8u32, true)] {
        let md_moe = vec![
            ("general.architecture".to_string(), Value::String("qwen2moe".into())),
            ("qwen2moe.block_count".into(), Value::U32(20)),
            ("qwen2moe.context_length".into(), Value::U32(512)),
            ("qwen2moe.embedding_length".into(), Value::U32(256)),
            ("qwen2moe.feed_forward_length".into(), Value::U32(256)),
            ("qwen2moe.attention.head_count".into(), Value::U32(4)),
            ("qwen2moe.attention.head_count_kv".into(), Value::U32(2)),
            ("qwen2moe.rope.freq_base".into(), Value::F32(10000.0)),
            ("qwen2moe.attention.layer_norm_rms_epsilon".into(), Value::F32(1e-6)),
            ("qwen2moe.expert_count".into(), Value::U32(n_exp)),
            ("qwen2moe.expert_used_count".into(), Value::U32(2)),
            ("qwen2moe.expert_feed_forward_length".into(), Value::U32(256)),
            ("general.file_type".into(), Value::U32(1)),
            ("tokenizer.ggml.model".into(), Value::String("gpt2".into())),
        ];
        let mut ms = vec![
            TensorSpec { name: "token_embd.weight".into(), ty: GgmlType::F16, dims: vec![256, 32] },
            TensorSpec { name: "output_norm.weight".into(), ty: GgmlType::F32, dims: vec![256] },
            TensorSpec { name: "output.weight".into(), ty: GgmlType::F16, dims: vec![256, 32] },
        ];
        for l in 0..20 {
            ms.push(TensorSpec { name: format!("blk.{l}.attn_k.weight"), ty: GgmlType::F16, dims: vec![256, 128] });
            ms.push(TensorSpec { name: format!("blk.{l}.attn_v.weight"), ty: GgmlType::F16, dims: vec![256, 128] });
            ms.push(TensorSpec { name: format!("blk.{l}.attn_output.weight"), ty: GgmlType::F16, dims: vec![256, 256] });
            ms.push(TensorSpec { name: format!("blk.{l}.ffn_gate_inp.weight"), ty: GgmlType::F32, dims: vec![256, n_exp as usize] });
            ms.push(TensorSpec { name: format!("blk.{l}.ffn_gate_inp_shexp.weight"), ty: GgmlType::F32, dims: vec![256] });
            ms.push(TensorSpec { name: format!("blk.{l}.ffn_down_exps.weight"), ty: GgmlType::F16, dims: vec![256, 256, n_exp as usize] });
            ms.push(TensorSpec { name: format!("blk.{l}.ffn_down_shexp.weight"), ty: GgmlType::F16, dims: vec![256, 256] });
        }
        let p_moe = tmp(&format!("moe-plan-{n_exp}.gguf"));
        {
            let mut f = std::fs::File::create(&p_moe).unwrap();
            let mut w = GgufWriter::new(&mut f, &md_moe, ms.clone()).unwrap();
            for s in &ms {
                let nb = s.dims.iter().product::<usize>() * s.ty.type_size();
                w.write_tensor(&vec![0u8; nb]).unwrap();
            }
            w.finish().unwrap();
        }
        let gm = Gguf::open(&p_moe, Device::Cpu).unwrap();
        let pm4 = plan(&gm, QuantType::Q4KM).unwrap();
        let pm5 = plan(&gm, QuantType::Q5KM).unwrap();
        let pm3 = plan(&gm, QuantType::Q3KM).unwrap();
        let promoted_more = [0usize, 1, 4, 7, 10, 13, 16, 17, 18, 19];
        for l in 0..20 {
            let ie = gm.tensors().iter().position(|t| t.name == format!("blk.{l}.ffn_down_exps.weight")).unwrap();
            let is = gm.tensors().iter().position(|t| t.name == format!("blk.{l}.ffn_down_shexp.weight")).unwrap();
            let ik = gm.tensors().iter().position(|t| t.name == format!("blk.{l}.attn_k.weight")).unwrap();
            let io = gm.tensors().iter().position(|t| t.name == format!("blk.{l}.attn_output.weight")).unwrap();
            let want_4 = if promoted_more.contains(&l) { GgmlType::Q6_K } else { GgmlType::Q4_K };
            let want_5 = if promoted_more.contains(&l) { GgmlType::Q6_K } else { GgmlType::Q5_K };
            let want_3 = if l == 0 { GgmlType::Q5_K } else { GgmlType::Q4_K };
            assert_eq!((pm4[ie], pm4[is]), (want_4, want_4), "L={l} E={n_exp} Q4_K_M");
            assert_eq!((pm5[ie], pm5[is]), (want_5, want_5), "L={l} E={n_exp} Q5_K_M");
            assert_eq!((pm3[ie], pm3[is]), (want_3, want_3), "L={l} E={n_exp} Q3_K_M");
            if mixtral_rule {
                assert_eq!(pm4[ik], GgmlType::Q8_0);
                assert_eq!(pm4[io], GgmlType::Q5_K);
            } else {
                assert_eq!(pm4[ik], GgmlType::Q4_K);
                assert_eq!(pm4[io], GgmlType::Q4_K);
            }
        }
    }
}

#[test]
fn end_to_end_quantize_q4_0_q5_1_q3_k_q5_k_gpu_eq_cpu() {
    // D = 256 so 256-element K-quants (Q3_K, Q5_K) and 32-element (Q4_0, Q5_1) run without fallback
    const D: usize = 256;
    const V: usize = 32;
    let md = vec![
        ("general.architecture".to_string(), Value::String("qwen3".into())),
        ("qwen3.block_count".into(), Value::U32(2)),
        ("qwen3.context_length".into(), Value::U32(256)),
        ("qwen3.embedding_length".into(), Value::U32(D as u32)),
        ("qwen3.feed_forward_length".into(), Value::U32(D as u32)),
        ("qwen3.attention.head_count".into(), Value::U32(4)),
        ("qwen3.attention.head_count_kv".into(), Value::U32(2)),
        ("qwen3.rope.freq_base".into(), Value::F32(10000.0)),
        ("qwen3.attention.layer_norm_rms_epsilon".into(), Value::F32(1e-6)),
        ("general.file_type".into(), Value::U32(0)),
        ("tokenizer.ggml.model".into(), Value::String("gpt2".into())),
    ];
    let mut rng = Rng::new(0x55aa_1122);
    let mut specs = Vec::new();
    let mut datas = Vec::new();
    let mut add = |name: String, dims: Vec<usize>, lo: f32, hi: f32| {
        let n: usize = dims.iter().product();
        datas.push(rng.vec(n, lo, hi));
        specs.push(TensorSpec { name, ty: GgmlType::F32, dims });
    };
    add("token_embd.weight".into(), vec![D, V], -0.15, 0.15);
    add("output_norm.weight".into(), vec![D], 0.9, 1.1);
    for l in 0..2 {
        let p = format!("blk.{l}");
        add(format!("{p}.attn_norm.weight"), vec![D], 0.9, 1.1);
        add(format!("{p}.attn_q.weight"), vec![D, D], -0.15, 0.15);
        add(format!("{p}.attn_k.weight"), vec![D, D / 2], -0.15, 0.15);
        add(format!("{p}.attn_v.weight"), vec![D, D / 2], -0.15, 0.15);
        add(format!("{p}.attn_output.weight"), vec![D, D], -0.15, 0.15);
        add(format!("{p}.attn_q_norm.weight"), vec![64], 0.9, 1.1);
        add(format!("{p}.attn_k_norm.weight"), vec![64], 0.9, 1.1);
        add(format!("{p}.ffn_norm.weight"), vec![D], 0.9, 1.1);
        add(format!("{p}.ffn_gate.weight"), vec![D, D], -0.15, 0.15);
        add(format!("{p}.ffn_up.weight"), vec![D, D], -0.15, 0.15);
        add(format!("{p}.ffn_down.weight"), vec![D, D], -0.15, 0.15);
    }
    let src = tmp("dense256.gguf");
    {
        let mut f = std::fs::File::create(&src).unwrap();
        let mut w = GgufWriter::new(&mut f, &md, specs.clone()).unwrap();
        for d in &datas {
            let b: Vec<u8> = d.iter().flat_map(|v| v.to_le_bytes()).collect();
            w.write_tensor(&b).unwrap();
        }
        w.finish().unwrap();
    }
    let mut entries = BTreeMap::new();
    for s in &specs {
        if s.dims.len() == 2 && s.name != "token_embd.weight" {
            let in_sum2 = (0..D).map(|c| 0.5 + (c % 19) as f32 * 0.2).collect();
            entries.insert(s.name.clone(), ImatrixEntry { in_sum2, counts: vec![32], in_sum: None });
        }
    }
    let im = Imatrix { format: ImatrixFormat::Gguf, entries, datasets: vec!["c.txt".into()], chunk_count: 2, chunk_size: 16 };
    let im_path = tmp("dense256-im.gguf");
    std::fs::write(&im_path, im.to_gguf_bytes().unwrap()).unwrap();
    let qim = QuantImatrix::open(&im_path).unwrap();

    let dense_m = Gguf::open(&src, Device::Cpu).unwrap().load_model().unwrap();
    let toks = [1u32, 7, 13, 22];
    let dense_l = dense_m.forward(&toks, &mut dense_m.new_cache(), false).unwrap().to_vec().unwrap();
    let norm: f32 = dense_l.iter().map(|x| x * x).sum::<f32>().sqrt();

    for (qt, max_rel) in [
        (QuantType::Q5KM, 0.12f32),
        (QuantType::Q5KS, 0.12),
        (QuantType::Q5_1, 0.15),
        (QuantType::Q4_0, 0.30),
        (QuantType::Q3KM, 0.35),
        (QuantType::Q3KS, 0.45),
    ] {
        for with_im in [false, true] {
            let out = tmp(&format!("d256-{qt:?}-{with_im}.gguf"));
            let opts = QuantizeOptions {
                threads: 2,
                imatrix: with_im.then(|| qim.clone()),
            };
            quantize_gguf(&src, &out, qt, &opts).unwrap();
            let mc = Gguf::open(&out, Device::Cpu).unwrap().load_model().unwrap();
            let mg = Gguf::open(&out, Device::Gpu).unwrap().load_model().unwrap();
            let lc = mc.forward(&toks, &mut mc.new_cache(), false).unwrap().to_vec().unwrap();
            let lg = mg.forward(&toks, &mut mg.new_cache(), false).unwrap().to_vec().unwrap();
            assert!(lc.iter().zip(&lg).all(|(a, b)| a.to_bits() == b.to_bits()), "{qt:?} im={with_im}: GPU != CPU");
            let err: f32 = lc.iter().zip(&dense_l).map(|(a, b)| (a - b) * (a - b)).sum::<f32>().sqrt();
            assert!(err / norm < max_rel, "{qt:?} im={with_im}: rel err {} >= {max_rel}", err / norm);
        }
    }
}

#[test]
fn sparse_moe_v5_fused_3d_matches_per_expert_2d_bit_for_bit() {
    const D: usize = 16;
    const H: usize = 2;
    const HKV: usize = 1;
    const HD: usize = 8;
    const E: usize = 3;
    const IM: usize = 12;
    const V: usize = 24;

    let cfg_json = format!(
        r#"{{"model_type":"qwen3_moe","hidden_size":{D},"num_hidden_layers":1,"num_attention_heads":{H},
        "num_key_value_heads":{HKV},"head_dim":{HD},"moe_intermediate_size":{IM},
        "num_experts":{E},"num_experts_per_tok":2,"norm_topk_prob":true,"vocab_size":{V},
        "rms_norm_eps":1e-6,"rope_theta":10000.0,"tie_word_embeddings":true}}"#
    );
    let cfg = Config::from_json(&json::parse(&cfg_json).unwrap()).unwrap();
    let mut rng = Rng::new(0x7777);
    let mut base: HashMap<String, Array> = HashMap::new();
    let mut put = |k: &str, sh: &[usize], lo: f32, hi: f32| {
        let n: usize = sh.iter().product();
        base.insert(k.into(), Array::from_slice(&rng.vec(n, lo, hi), sh, Device::Cpu).unwrap());
    };
    put("model.embed_tokens.weight", &[V, D], -0.2, 0.2);
    put("model.norm.weight", &[D], 0.8, 1.2);
    put("model.layers.0.input_layernorm.weight", &[D], 0.8, 1.2);
    put("model.layers.0.post_attention_layernorm.weight", &[D], 0.8, 1.2);
    put("model.layers.0.self_attn.q_proj.weight", &[H * HD, D], -0.2, 0.2);
    put("model.layers.0.self_attn.k_proj.weight", &[HKV * HD, D], -0.2, 0.2);
    put("model.layers.0.self_attn.v_proj.weight", &[HKV * HD, D], -0.2, 0.2);
    put("model.layers.0.self_attn.o_proj.weight", &[D, H * HD], -0.2, 0.2);
    put("model.layers.0.self_attn.q_norm.weight", &[HD], 0.8, 1.2);
    put("model.layers.0.self_attn.k_norm.weight", &[HD], 0.8, 1.2);
    put("model.layers.0.mlp.gate.weight", &[E, D], -0.4, 0.4);

    let mut w_2d = base.clone();
    let mut gu_3d = Vec::with_capacity(E * 2 * IM * D);
    let mut dn_3d = Vec::with_capacity(E * D * IM);
    for e in 0..E {
        let g = rng.vec(IM * D, -0.2, 0.2);
        let u = rng.vec(IM * D, -0.2, 0.2);
        let d = rng.vec(D * IM, -0.2, 0.2);
        w_2d.insert(format!("model.layers.0.mlp.experts.{e}.gate_proj.weight"), Array::from_slice(&g, &[IM, D], Device::Cpu).unwrap());
        w_2d.insert(format!("model.layers.0.mlp.experts.{e}.up_proj.weight"), Array::from_slice(&u, &[IM, D], Device::Cpu).unwrap());
        w_2d.insert(format!("model.layers.0.mlp.experts.{e}.down_proj.weight"), Array::from_slice(&d, &[D, IM], Device::Cpu).unwrap());
        gu_3d.extend_from_slice(&g);
        gu_3d.extend_from_slice(&u);
        dn_3d.extend_from_slice(&d);
    }
    let mut w_v5 = base;
    w_v5.insert("model.layers.0.mlp.experts.gate_up_proj".into(), Array::from_slice(&gu_3d, &[E, 2 * IM, D], Device::Cpu).unwrap());
    w_v5.insert("model.layers.0.mlp.experts.down_proj".into(), Array::from_slice(&dn_3d, &[E, D, IM], Device::Cpu).unwrap());

    let m_2d = LlamaModel::from_weights(cfg.clone(), &Weights::from_arrays(w_2d), Device::Cpu).unwrap();
    let m_v5 = LlamaModel::from_weights(cfg, &Weights::from_arrays(w_v5), Device::Cpu).unwrap();
    let toks = [2u32, 5, 11, 19];
    let l_2d = m_2d.forward(&toks, &mut m_2d.new_cache(), false).unwrap().to_vec().unwrap();
    let l_v5 = m_v5.forward(&toks, &mut m_v5.new_cache(), false).unwrap().to_vec().unwrap();
    assert!(l_2d.iter().zip(&l_v5).all(|(a, b)| a.to_bits() == b.to_bits()));
}

#[test]
fn hf_to_gguf_qwen35_qwen2moe_qwen3moe_qwen35moe_roundtrip_bit_identical() {
    const D: usize = 32;
    const H: usize = 2;
    const HKV: usize = 1;
    const HD: usize = 16;
    const F: usize = 64;
    const E: usize = 4;
    const IM: usize = 32;
    const ISH: usize = 32;
    const V: usize = 704;
    const HK: usize = 2;
    const HV: usize = 4;
    const DK: usize = 4;
    const DV: usize = 4;
    const K: usize = 4;
    const C: usize = 2 * HK * DK + HV * DV; // 32

    let mut opts = ConvertOptions::new(GgmlType::BF16);
    opts.pre_tokenizer = Some("qwen2".into());
    let toks = [1u32, 9, 17, 33, 42];

    for arch in [HfArch::Qwen2Moe, HfArch::Qwen3Moe, HfArch::Qwen35, HfArch::Qwen35Moe] {
        let dir = tmp(&format!("hf-conv-{}", arch.gguf_name()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        write_qwen_tokenizer(&dir);

        let mut rng = Rng::new(0xabc0 + arch as u64);
        let mut tensors: Vec<(String, Array)> = Vec::new();
        let mut add = |name: String, sh: &[usize], dt: Dtype, lo: f32, hi: f32| {
            let n: usize = sh.iter().product();
            let v: Vec<f32> = (0..n)
                .map(|_| {
                    let x = rng.f32(lo, hi);
                    if dt == Dtype::BF16 { reference::fp::bf16_to_f32(reference::fp::f32_to_bf16(x)) } else { x }
                })
                .collect();
            let a = Array::from_slice(&v, sh, Device::Cpu).unwrap().astype(dt);
            rustmlx::eval(&[&a]).unwrap();
            tensors.push((name, a));
        };

        let is_hyb = arch.is_hybrid();
        let is_moe = arch.is_moe();
        let pfx = if is_hyb { "model.language_model" } else { "model" };
        add(format!("{pfx}.embed_tokens.weight"), &[V, D], Dtype::BF16, -0.2, 0.2);
        add(format!("{pfx}.norm.weight"), &[D], Dtype::BF16, if is_hyb { -0.15 } else { 0.85 }, if is_hyb { 0.15 } else { 1.15 });
        if is_hyb {
            // Verify visual + MTP tensors are cleanly skipped on ConditionalGeneration checkpoints
            add("model.visual.patch_embed.proj.weight".into(), &[4, 3, 2, 2, 2], Dtype::BF16, -0.1, 0.1);
            add("mtp.fc.weight".into(), &[D, D], Dtype::BF16, -0.1, 0.1);
        }

        for l in 0..2 {
            let lp = format!("{pfx}.layers.{l}");
            let zc_lo = if is_hyb { -0.15 } else { 0.85 };
            let zc_hi = if is_hyb { 0.15 } else { 1.15 };
            add(format!("{lp}.input_layernorm.weight"), &[D], Dtype::BF16, zc_lo, zc_hi);
            add(format!("{lp}.post_attention_layernorm.weight"), &[D], Dtype::BF16, zc_lo, zc_hi);
            if is_hyb && l == 0 {
                add(format!("{lp}.linear_attn.in_proj_qkv.weight"), &[C, D], Dtype::BF16, -0.2, 0.2);
                add(format!("{lp}.linear_attn.in_proj_z.weight"), &[HV * DV, D], Dtype::BF16, -0.2, 0.2);
                add(format!("{lp}.linear_attn.in_proj_b.weight"), &[HV, D], Dtype::BF16, -0.2, 0.2);
                add(format!("{lp}.linear_attn.in_proj_a.weight"), &[HV, D], Dtype::BF16, -0.2, 0.2);
                add(format!("{lp}.linear_attn.A_log"), &[HV], Dtype::F32, -1.2, -0.1);
                add(format!("{lp}.linear_attn.dt_bias"), &[HV], Dtype::BF16, -0.2, 0.2);
                add(format!("{lp}.linear_attn.conv1d.weight"), &[C, 1, K], Dtype::BF16, -0.2, 0.2);
                add(format!("{lp}.linear_attn.norm.weight"), &[DV], Dtype::F32, 0.85, 1.15);
                add(format!("{lp}.linear_attn.out_proj.weight"), &[D, HV * DV], Dtype::BF16, -0.2, 0.2);
            } else {
                let q_rows = H * HD * if is_hyb { 2 } else { 1 };
                add(format!("{lp}.self_attn.q_proj.weight"), &[q_rows, D], Dtype::BF16, -0.2, 0.2);
                add(format!("{lp}.self_attn.k_proj.weight"), &[HKV * HD, D], Dtype::BF16, -0.2, 0.2);
                add(format!("{lp}.self_attn.v_proj.weight"), &[HKV * HD, D], Dtype::BF16, -0.2, 0.2);
                add(format!("{lp}.self_attn.o_proj.weight"), &[D, H * HD], Dtype::BF16, -0.2, 0.2);
                if arch.has_qk_norm() {
                    add(format!("{lp}.self_attn.q_norm.weight"), &[HD], Dtype::BF16, zc_lo, zc_hi);
                    add(format!("{lp}.self_attn.k_norm.weight"), &[HD], Dtype::BF16, zc_lo, zc_hi);
                }
            }
            if is_moe {
                add(format!("{lp}.mlp.gate.weight"), &[E, D], Dtype::BF16, -0.3, 0.3);
                if arch == HfArch::Qwen2Moe {
                    // Per-expert 2-D layout + shared expert
                    for e in 0..E {
                        add(format!("{lp}.mlp.experts.{e}.gate_proj.weight"), &[IM, D], Dtype::BF16, -0.2, 0.2);
                        add(format!("{lp}.mlp.experts.{e}.up_proj.weight"), &[IM, D], Dtype::BF16, -0.2, 0.2);
                        add(format!("{lp}.mlp.experts.{e}.down_proj.weight"), &[D, IM], Dtype::BF16, -0.2, 0.2);
                    }
                } else {
                    // Transformers v5 fused 3-D layout
                    add(format!("{lp}.mlp.experts.gate_up_proj"), &[E, 2 * IM, D], Dtype::BF16, -0.2, 0.2);
                    add(format!("{lp}.mlp.experts.down_proj"), &[E, D, IM], Dtype::BF16, -0.2, 0.2);
                }
                if matches!(arch, HfArch::Qwen2Moe | HfArch::Qwen35Moe) {
                    add(format!("{lp}.mlp.shared_expert.gate_proj.weight"), &[ISH, D], Dtype::BF16, -0.2, 0.2);
                    add(format!("{lp}.mlp.shared_expert.up_proj.weight"), &[ISH, D], Dtype::BF16, -0.2, 0.2);
                    add(format!("{lp}.mlp.shared_expert.down_proj.weight"), &[D, ISH], Dtype::BF16, -0.2, 0.2);
                    add(format!("{lp}.mlp.shared_expert_gate.weight"), &[1, D], Dtype::BF16, -0.2, 0.2);
                }
            } else {
                add(format!("{lp}.mlp.gate_proj.weight"), &[F, D], Dtype::BF16, -0.2, 0.2);
                add(format!("{lp}.mlp.up_proj.weight"), &[F, D], Dtype::BF16, -0.2, 0.2);
                add(format!("{lp}.mlp.down_proj.weight"), &[D, F], Dtype::BF16, -0.2, 0.2);
            }
        }

        let refs: Vec<(&str, &Array)> = tensors.iter().map(|(n, a)| (n.as_str(), a)).collect();
        rustmlx::safetensors::save(dir.join("model.safetensors"), &refs, &[]).unwrap();

        let cfg_str = match arch {
            HfArch::Qwen2Moe => format!(
                r#"{{"architectures":["Qwen2MoeForCausalLM"],"model_type":"qwen2_moe",
                "hidden_size":{D},"intermediate_size":{F},"num_hidden_layers":2,"num_attention_heads":{H},
                "num_key_value_heads":{HKV},"head_dim":{HD},"vocab_size":{V},"rms_norm_eps":1e-6,"rope_theta":10000.0,
                "tie_word_embeddings":true,"num_experts":{E},"num_experts_per_tok":2,"moe_intermediate_size":{IM},
                "shared_expert_intermediate_size":{ISH},"norm_topk_prob":false}}"#
            ),
            HfArch::Qwen3Moe => format!(
                r#"{{"architectures":["Qwen3MoeForCausalLM"],"model_type":"qwen3_moe",
                "hidden_size":{D},"num_hidden_layers":2,"num_attention_heads":{H},"num_key_value_heads":{HKV},
                "head_dim":{HD},"vocab_size":{V},"rms_norm_eps":1e-6,"rope_theta":10000.0,"tie_word_embeddings":true,
                "num_experts":{E},"num_experts_per_tok":2,"moe_intermediate_size":{IM},"norm_topk_prob":true}}"#
            ),
            HfArch::Qwen35 => format!(
                r#"{{"architectures":["Qwen3_5ForConditionalGeneration"],"model_type":"qwen3_5","tie_word_embeddings":true,
                "text_config":{{"model_type":"qwen3_5_text","hidden_size":{D},"intermediate_size":{F},"num_hidden_layers":2,
                "num_attention_heads":{H},"num_key_value_heads":{HKV},"head_dim":{HD},"vocab_size":{V},"rms_norm_eps":1e-6,
                "full_attention_interval":2,"layer_types":["linear_attention","full_attention"],
                "linear_conv_kernel_dim":{K},"linear_key_head_dim":{DK},"linear_num_key_heads":{HK},
                "linear_num_value_heads":{HV},"linear_value_head_dim":{DV},
                "rope_parameters":{{"rope_type":"default","rope_theta":10000.0,"partial_rotary_factor":0.5,"mrope_section":[1,1,2]}}}}}}"#
            ),
            HfArch::Qwen35Moe => format!(
                r#"{{"architectures":["Qwen3_5MoeForConditionalGeneration"],"model_type":"qwen3_5_moe","tie_word_embeddings":true,
                "text_config":{{"model_type":"qwen3_5_moe_text","hidden_size":{D},"num_hidden_layers":2,
                "num_attention_heads":{H},"num_key_value_heads":{HKV},"head_dim":{HD},"vocab_size":{V},"rms_norm_eps":1e-6,
                "full_attention_interval":2,"layer_types":["linear_attention","full_attention"],
                "linear_conv_kernel_dim":{K},"linear_key_head_dim":{DK},"linear_num_key_heads":{HK},
                "linear_num_value_heads":{HV},"linear_value_head_dim":{DV},
                "num_experts":{E},"num_experts_per_tok":2,"moe_intermediate_size":{IM},"shared_expert_intermediate_size":{ISH},
                "rope_parameters":{{"rope_type":"default","rope_theta":10000.0,"partial_rotary_factor":0.5,"mrope_section":[1,1,2]}}}}}}"#
            ),
            _ => unreachable!(),
        };
        std::fs::write(dir.join("config.json"), cfg_str).unwrap();

        // lossless_outtype detects BF16 even on v5 3-D expert checkpoints + F32 A_log + 5-D visual
        assert_eq!(lossless_outtype(&dir).unwrap(), GgmlType::BF16, "{arch:?}");

        let out_gguf = dir.join("converted.gguf");
        let mut o = opts.clone();
        if is_hyb {
            o.pre_tokenizer = Some("qwen35".into());
        }
        convert_hf_dir(&dir, &out_gguf, &o).unwrap();

        // Verify metadata on hybrid checkpoints includes rope.dimension_sections [1, 1, 2, 0]
        if is_hyb {
            let g = Gguf::open(&out_gguf, Device::Cpu).unwrap();
            assert_eq!(
                g.get(&format!("{}.rope.dimension_sections", arch.gguf_name())),
                Some(&Value::Array(ArrayValue::I32(vec![1, 1, 2, 0])))
            );
        }

        // Lossless forward logits equivalence: safetensors == converted GGUF on both CPU and GPU!
        for dev in [Device::Cpu, Device::Gpu] {
            let m_hf = LlamaModel::load(&dir, dev).unwrap();
            let m_gg = Gguf::open(&out_gguf, dev).unwrap().load_model().unwrap();
            let l_hf = m_hf.forward(&toks, &mut m_hf.new_cache(), false).unwrap().to_vec().unwrap();
            let l_gg = m_gg.forward(&toks, &mut m_gg.new_cache(), false).unwrap().to_vec().unwrap();
            assert!(
                l_hf.iter().zip(&l_gg).all(|(a, b)| a.to_bits() == b.to_bits()),
                "{arch:?} {dev:?}: HF safetensors vs converted GGUF logits differ"
            );
        }

        // Also quantize Qwen35Moe converted GGUF -> Q4_K_M (exercises 32-col row-length fallbacks
        // Q4_K -> Q5_0, Q6_K -> Q8_0 across hybrid + 3-D MoE) and verify GPU == CPU!
        if arch == HfArch::Qwen35Moe {
            let q_path = dir.join("q4km.gguf");
            quantize_gguf(&out_gguf, &q_path, QuantType::Q4KM, &QuantizeOptions::default()).unwrap();
            let mc = Gguf::open(&q_path, Device::Cpu).unwrap().load_model().unwrap();
            let mg = Gguf::open(&q_path, Device::Gpu).unwrap().load_model().unwrap();
            let lc = mc.forward(&toks, &mut mc.new_cache(), false).unwrap().to_vec().unwrap();
            let lg = mg.forward(&toks, &mut mg.new_cache(), false).unwrap().to_vec().unwrap();
            assert!(lc.iter().zip(&lg).all(|(a, b)| a.to_bits() == b.to_bits()));
        }
    }
}

/// Byte-for-byte whole-file verification against `llama-quantize` across all new
/// `QuantType`s (`Q4_0`, `Q5_1`, `Q3_K_S`, `Q3_K_M`, `Q5_K_S`, `Q5_K_M`) and 3-D MoE `--imatrix`.
#[test]
#[ignore = "needs RUSTMLX_LLAMA_QUANTIZE (the llama-quantize binary)"]
fn extended_types_and_moe_imatrix_agree_with_llama_quantize() {
    let lq = std::env::var("RUSTMLX_LLAMA_QUANTIZE").expect("RUSTMLX_LLAMA_QUANTIZE");
    const D: usize = 256;
    const E: usize = 4;
    const V: usize = 32;

    let md = vec![
        ("general.architecture".to_string(), Value::String("qwen2moe".into())),
        ("general.name".into(), Value::String("moe-llama-check".into())),
        ("qwen2moe.block_count".into(), Value::U32(4)),
        ("qwen2moe.context_length".into(), Value::U32(512)),
        ("qwen2moe.embedding_length".into(), Value::U32(D as u32)),
        ("qwen2moe.feed_forward_length".into(), Value::U32(D as u32)),
        ("qwen2moe.attention.head_count".into(), Value::U32(4)),
        ("qwen2moe.attention.head_count_kv".into(), Value::U32(2)),
        ("qwen2moe.rope.freq_base".into(), Value::F32(10000.0)),
        ("qwen2moe.attention.layer_norm_rms_epsilon".into(), Value::F32(1e-6)),
        ("qwen2moe.expert_count".into(), Value::U32(E as u32)),
        ("qwen2moe.expert_used_count".into(), Value::U32(2)),
        ("qwen2moe.expert_feed_forward_length".into(), Value::U32(D as u32)),
        ("qwen2moe.expert_shared_feed_forward_length".into(), Value::U32(D as u32)),
        ("general.file_type".into(), Value::U32(1)),
        ("tokenizer.ggml.model".into(), Value::String("gpt2".into())),
    ];
    let mut rng = Rng::new(0x1234_abcd);
    let mut items: Vec<(TensorSpec, Vec<u8>)> = Vec::new();
    let mut add = |name: String, ty: GgmlType, dims: Vec<usize>| {
        let n: usize = dims.iter().product();
        let raw: Vec<u8> = if ty == GgmlType::F32 {
            (0..n).flat_map(|_| (1.0 + rng.f32(-0.2, 0.2)).to_le_bytes()).collect()
        } else {
            (0..n).flat_map(|_| reference::fp::f32_to_f16(rng.f32(-0.2, 0.2)).to_le_bytes()).collect()
        };
        items.push((TensorSpec { name, ty, dims }, raw));
    };
    add("output.weight".into(), GgmlType::F16, vec![D, V]);
    add("output_norm.weight".into(), GgmlType::F32, vec![D]);
    add("token_embd.weight".into(), GgmlType::F16, vec![D, V]);
    for l in 0..4 {
        let b = format!("blk.{l}");
        add(format!("{b}.attn_k.weight"), GgmlType::F16, vec![D, D / 2]);
        add(format!("{b}.attn_norm.weight"), GgmlType::F32, vec![D]);
        add(format!("{b}.attn_output.weight"), GgmlType::F16, vec![D, D]);
        add(format!("{b}.attn_q.weight"), GgmlType::F16, vec![D, D]);
        add(format!("{b}.attn_v.weight"), GgmlType::F16, vec![D, D / 2]);
        add(format!("{b}.ffn_down_exps.weight"), GgmlType::F16, vec![D, D, E]);
        add(format!("{b}.ffn_down_shexp.weight"), GgmlType::F16, vec![D, D]);
        add(format!("{b}.ffn_gate_exps.weight"), GgmlType::F16, vec![D, D, E]);
        add(format!("{b}.ffn_gate_inp.weight"), GgmlType::F32, vec![D, E]);
        add(format!("{b}.ffn_gate_inp_shexp.weight"), GgmlType::F32, vec![D]);
        add(format!("{b}.ffn_gate_shexp.weight"), GgmlType::F16, vec![D, D]);
        add(format!("{b}.ffn_norm.weight"), GgmlType::F32, vec![D]);
        add(format!("{b}.ffn_up_exps.weight"), GgmlType::F16, vec![D, D, E]);
        add(format!("{b}.ffn_up_shexp.weight"), GgmlType::F16, vec![D, D]);
    }
    items.sort_by_key(|(s, _)| {
        let l = s.name.strip_prefix("blk.").and_then(|r| r.split('.').next()).and_then(|x| x.parse::<i64>().ok()).unwrap_or(-1);
        (l, s.name.clone())
    });
    let src = tmp("moe-lq-src.gguf");
    {
        let mut f = std::fs::File::create(&src).unwrap();
        let specs: Vec<_> = items.iter().map(|(s, _)| s.clone()).collect();
        let mut w = GgufWriter::new(&mut f, &md, specs).unwrap();
        for (_, raw) in &items {
            w.write_tensor(raw).unwrap();
        }
        w.finish().unwrap();
    }

    // Build 2-D + 3-D per-expert imatrix (with distinct weights per expert!)
    let mut entries = BTreeMap::new();
    for (s, _) in &items {
        if s.name == "token_embd.weight" || s.ty == GgmlType::F32 {
            continue;
        }
        let n_mat = s.dims.get(2).copied().unwrap_or(1);
        let in_sum2 = (0..n_mat * D).map(|i| rng.f32(0.1, 3.0) * 50.0 + (i % 7) as f32).collect();
        let counts = (0..n_mat).map(|m| 50 + (m * 10) as i64).collect();
        entries.insert(s.name.clone(), ImatrixEntry { in_sum2, counts, in_sum: None });
    }
    let im = Imatrix { format: ImatrixFormat::Gguf, entries, datasets: vec!["moe.txt".into()], chunk_count: 4, chunk_size: 50 };
    let im_path = tmp("moe-lq-im.gguf");
    std::fs::write(&im_path, im.to_gguf_bytes().unwrap()).unwrap();

    for (qt, cli_ty) in [
        (QuantType::Q4_0, "Q4_0"),
        (QuantType::Q5_1, "Q5_1"),
        (QuantType::Q3KS, "Q3_K_S"),
        (QuantType::Q3KM, "Q3_K_M"),
        (QuantType::Q5KS, "Q5_K_S"),
        (QuantType::Q5KM, "Q5_K_M"),
    ] {
        for use_im in [false, true] {
            let theirs = tmp(&format!("lq-{cli_ty}-{use_im}-theirs.gguf"));
            let mut cmd = std::process::Command::new(&lq);
            if use_im {
                cmd.arg("--imatrix").arg(&im_path);
            }
            let out = cmd.arg(&src).arg(&theirs).arg(cli_ty).output().unwrap();
            assert!(out.status.success(), "{cli_ty}: {}", String::from_utf8_lossy(&out.stderr));

            let ours = tmp(&format!("lq-{cli_ty}-{use_im}-ours.gguf"));
            let qopts = QuantizeOptions {
                threads: 2,
                imatrix: use_im.then(|| QuantImatrix::open(&im_path).unwrap()),
            };
            quantize_gguf(&src, &ours, qt, &qopts).unwrap();
            assert!(
                std::fs::read(&ours).unwrap() == std::fs::read(&theirs).unwrap(),
                "{cli_ty} im={use_im}: whole GGUF file differs from llama-quantize!"
            );
            let _ = std::fs::remove_file(&ours);
            let _ = std::fs::remove_file(&theirs);
        }
    }
    let _ = std::fs::remove_file(&src);
}


#[test]
fn review_regressions_shared_expert_f32_residual_lora_and_hf_conv_guards() {
    use rustmlx::gguf::GgufLoadOptions;
    use rustmlx::lora::{LoraAdapter, LoraConfig};
    use rustmlx::nn::Linear;

    // 1. Mixed-output Linear::forward_with widens BF16 bias cleanly when input x is F32
    let w = Array::from_slice(&[0.5f32; 16], &[4, 4], Device::Cpu).unwrap().astype(Dtype::BF16);
    let b = Array::from_slice(&[0.25f32, -0.5, 1.0, 0.0], &[4], Device::Cpu).unwrap().astype(Dtype::BF16);
    let lin = Linear::Dense { w, bias: Some(b) };
    let x = Array::from_slice(&[1.0f32; 8], &[2, 4], Device::Cpu).unwrap();
    let y = lin.forward_with(&x, rustmlx::MatmulImpl::Exact).unwrap();
    assert_eq!(y.dtype(), Dtype::F32);
    assert_eq!(y.shape(), &[2, 4]);

    // 2. SparseMoe::load fails closed when shared_expert_intermediate_size is configured without weights,
    // and populates config.moe.shared_intermediate_size when weights exist without the config key
    const D: usize = 8;
    const V: usize = 16;
    let mk_moe_weights = |with_shared: bool| {
        let mut m = HashMap::new();
        let mut put = |k: &str, sh: &[usize]| {
            let n: usize = sh.iter().product();
            m.insert(k.to_string(), Array::from_slice(&vec![0.1f32; n], sh, Device::Cpu).unwrap());
        };
        put("model.embed_tokens.weight", &[V, D]);
        put("model.norm.weight", &[D]);
        put("model.layers.0.input_layernorm.weight", &[D]);
        put("model.layers.0.post_attention_layernorm.weight", &[D]);
        put("model.layers.0.self_attn.q_proj.weight", &[D, D]);
        put("model.layers.0.self_attn.k_proj.weight", &[D, D]);
        put("model.layers.0.self_attn.v_proj.weight", &[D, D]);
        put("model.layers.0.self_attn.o_proj.weight", &[D, D]);
        put("model.layers.0.self_attn.q_norm.weight", &[4]);
        put("model.layers.0.self_attn.k_norm.weight", &[4]);
        put("model.layers.0.mlp.gate.weight", &[2, D]);
        put("model.layers.0.mlp.experts.gate_up_proj", &[2, 16, D]);
        put("model.layers.0.mlp.experts.down_proj", &[2, D, 8]);
        if with_shared {
            put("model.layers.0.mlp.shared_expert.gate_proj.weight", &[12, D]);
            put("model.layers.0.mlp.shared_expert.up_proj.weight", &[12, D]);
            put("model.layers.0.mlp.shared_expert.down_proj.weight", &[D, 12]);
        }
        Weights::from_arrays(m)
    };
    let cfg_with_key = Config::from_json(&json::parse(&format!(
        r#"{{"model_type":"qwen3_moe","hidden_size":{D},"num_hidden_layers":1,"num_attention_heads":2,
        "num_key_value_heads":2,"head_dim":4,"moe_intermediate_size":8,"shared_expert_intermediate_size":12,
        "num_experts":2,"num_experts_per_tok":1,"vocab_size":{V},"rms_norm_eps":1e-6,"rope_theta":10000.0,"tie_word_embeddings":true}}"#
    )).unwrap()).unwrap();
    assert!(matches!(LlamaModel::from_weights(cfg_with_key, &mk_moe_weights(false), Device::Cpu), Err(rustmlx::Error::Format(_))));

    let cfg_no_key = Config::from_json(&json::parse(&format!(
        r#"{{"model_type":"qwen3_moe","hidden_size":{D},"num_hidden_layers":1,"num_attention_heads":2,
        "num_key_value_heads":2,"head_dim":4,"moe_intermediate_size":8,
        "num_experts":2,"num_experts_per_tok":1,"vocab_size":{V},"rms_norm_eps":1e-6,"rope_theta":10000.0,"tie_word_embeddings":true}}"#
    )).unwrap()).unwrap();
    let loaded_moe = LlamaModel::from_weights(cfg_no_key, &mk_moe_weights(true), Device::Cpu).unwrap();
    assert_eq!(loaded_moe.config.moe.as_ref().unwrap().shared_intermediate_size, Some(12));
    let sh_cfg = LoraConfig { target_modules: LoraConfig::parse_targets("shared-expert").unwrap(), ..LoraConfig::for_model(&loaded_moe.config) };
    assert!(LoraAdapter::new(&loaded_moe, sh_cfg).is_ok());

    // 3. --f32-residual GGUF model rejects LoraAdapter::install_into and LoraAdapter::load_into
    let gg_path = tmp("f32res-lora-guard.gguf");
    let md = vec![
        ("general.architecture".to_string(), Value::String("qwen3".into())),
        ("qwen3.block_count".into(), Value::U32(1)),
        ("qwen3.context_length".into(), Value::U32(128)),
        ("qwen3.embedding_length".into(), Value::U32(D as u32)),
        ("qwen3.feed_forward_length".into(), Value::U32(16)),
        ("qwen3.attention.head_count".into(), Value::U32(2)),
        ("qwen3.attention.head_count_kv".into(), Value::U32(2)),
        ("qwen3.rope.freq_base".into(), Value::F32(10000.0)),
        ("qwen3.attention.layer_norm_rms_epsilon".into(), Value::F32(1e-6)),
        ("general.file_type".into(), Value::U32(1)),
        ("tokenizer.ggml.model".into(), Value::String("gpt2".into())),
    ];
    let specs = vec![
        TensorSpec { name: "token_embd.weight".into(), ty: GgmlType::F16, dims: vec![D, V] },
        TensorSpec { name: "output_norm.weight".into(), ty: GgmlType::F32, dims: vec![D] },
        TensorSpec { name: "blk.0.attn_norm.weight".into(), ty: GgmlType::F32, dims: vec![D] },
        TensorSpec { name: "blk.0.attn_q.weight".into(), ty: GgmlType::F16, dims: vec![D, D] },
        TensorSpec { name: "blk.0.attn_k.weight".into(), ty: GgmlType::F16, dims: vec![D, D] },
        TensorSpec { name: "blk.0.attn_v.weight".into(), ty: GgmlType::F16, dims: vec![D, D] },
        TensorSpec { name: "blk.0.attn_output.weight".into(), ty: GgmlType::F16, dims: vec![D, D] },
        TensorSpec { name: "blk.0.attn_q_norm.weight".into(), ty: GgmlType::F32, dims: vec![4] },
        TensorSpec { name: "blk.0.attn_k_norm.weight".into(), ty: GgmlType::F32, dims: vec![4] },
        TensorSpec { name: "blk.0.ffn_norm.weight".into(), ty: GgmlType::F32, dims: vec![D] },
        TensorSpec { name: "blk.0.ffn_gate.weight".into(), ty: GgmlType::F16, dims: vec![D, 16] },
        TensorSpec { name: "blk.0.ffn_up.weight".into(), ty: GgmlType::F16, dims: vec![D, 16] },
        TensorSpec { name: "blk.0.ffn_down.weight".into(), ty: GgmlType::F16, dims: vec![16, D] },
    ];
    {
        let mut f = std::fs::File::create(&gg_path).unwrap();
        let mut w = GgufWriter::new(&mut f, &md, specs.clone()).unwrap();
        for s in &specs {
            let nb = s.dims.iter().product::<usize>() * s.ty.type_size();
            w.write_tensor(&vec![0u8; nb]).unwrap();
        }
        w.finish().unwrap();
    }
    let m_normal = Gguf::open(&gg_path, Device::Cpu).unwrap().load_model().unwrap();
    let ad = LoraAdapter::new(&m_normal, LoraConfig::for_model(&m_normal.config)).unwrap();
    let ad_dir = tmp("f32res-ad-dir");
    ad.save(&ad_dir).unwrap();
    let mut m_f32r = Gguf::open(&gg_path, Device::Cpu).unwrap().load_model_with(GgufLoadOptions { f32_residual: true }).unwrap();
    assert!(matches!(ad.install_into(&mut m_f32r), Err(rustmlx::Error::Unsupported(_))));
    assert!(matches!(LoraAdapter::load_into(&ad_dir, &mut m_f32r), Err(rustmlx::Error::Unsupported(_))));

    // 4. hf_to_gguf refuses F32 -> F16 overflow (1e5 > 65504) and incomplete layer checkpoints
    let ovf_dir = tmp("hf-f16-ovf");
    let _ = std::fs::remove_dir_all(&ovf_dir);
    std::fs::create_dir_all(&ovf_dir).unwrap();
    write_qwen_tokenizer(&ovf_dir);
    std::fs::write(
        ovf_dir.join("config.json"),
        format!(
            r#"{{"architectures":["Qwen3ForCausalLM"],"model_type":"qwen3","hidden_size":{D},"intermediate_size":16,
            "num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":2,"head_dim":4,"vocab_size":704,
            "rms_norm_eps":1e-6,"rope_theta":10000.0,"tie_word_embeddings":true}}"#
        ),
    )
    .unwrap();
    let big_emb = Array::from_slice(&vec![1.0e5f32; 704 * D], &[704, D], Device::Cpu).unwrap();
    let norm_a = Array::from_slice(&[1.0f32; D], &[D], Device::Cpu).unwrap();
    // Missing layer 0 tensors -> refused by check_layer_completeness
    rustmlx::safetensors::save(
        ovf_dir.join("model.safetensors"),
        &[("model.embed_tokens.weight", &big_emb), ("model.norm.weight", &norm_a)],
        &[],
    )
    .unwrap();
    let mut o = ConvertOptions::new(GgmlType::F16);
    o.pre_tokenizer = Some("qwen2".into());
    assert!(matches!(convert_hf_dir(&ovf_dir, &ovf_dir.join("inc.gguf"), &o), Err(rustmlx::Error::Format(_))));

    // Complete layer 0 tensors -> refused by F16 overflow check on 1e5 embed_tokens
    let mat_dd = Array::from_slice(&[0.1f32; D * D], &[D, D], Device::Cpu).unwrap();
    let mat_fd = Array::from_slice(&[0.1f32; 16 * D], &[16, D], Device::Cpu).unwrap();
    let mat_df = Array::from_slice(&[0.1f32; D * 16], &[D, 16], Device::Cpu).unwrap();
    let qkn = Array::from_slice(&[1.0f32; 4], &[4], Device::Cpu).unwrap();
    rustmlx::safetensors::save(
        ovf_dir.join("model.safetensors"),
        &[
            ("model.embed_tokens.weight", &big_emb),
            ("model.norm.weight", &norm_a),
            ("model.layers.0.input_layernorm.weight", &norm_a),
            ("model.layers.0.post_attention_layernorm.weight", &norm_a),
            ("model.layers.0.self_attn.q_proj.weight", &mat_dd),
            ("model.layers.0.self_attn.k_proj.weight", &mat_dd),
            ("model.layers.0.self_attn.v_proj.weight", &mat_dd),
            ("model.layers.0.self_attn.o_proj.weight", &mat_dd),
            ("model.layers.0.self_attn.q_norm.weight", &qkn),
            ("model.layers.0.self_attn.k_norm.weight", &qkn),
            ("model.layers.0.mlp.gate_proj.weight", &mat_fd),
            ("model.layers.0.mlp.up_proj.weight", &mat_fd),
            ("model.layers.0.mlp.down_proj.weight", &mat_df),
        ],
        &[],
    )
    .unwrap();
    assert!(matches!(convert_hf_dir(&ovf_dir, &ovf_dir.join("ovf.gguf"), &o), Err(rustmlx::Error::Unsupported(_))));
}
