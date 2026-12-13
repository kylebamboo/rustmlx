//! Contract and integration tests for native `rustmlx::imatrix::collect`
//! (`docs/FP_CONTRACT_IMATRIX.md`):
//! - Dense, Qwen3.5 hybrid (`Hk < Hv` value-head tiling), and sparse MoE (`scatter_add_rows`
//!   per-expert 3-D `in_sum2` + `counts` + `SharedExpert`).
//! - `GPU == CPU` 0-ULP byte-identical `Imatrix` across multi-chunk collection.
//! - `.gguf` and legacy `.dat` serialization round-trips.
//! - End-to-end `collect_imatrix` -> `quantize_gguf` on dense and 3-D MoE GGUF models.

#![allow(clippy::unwrap_used)]

use rustmlx::gguf::{GgmlType, Gguf, Value};
use rustmlx::gguf_quantize::{QuantImatrix, QuantType, QuantizeOptions, quantize_gguf};
use rustmlx::gguf_write::{GgufWriter, TensorSpec};
use rustmlx::imatrix::{CollectOptions, Imatrix, collect_imatrix};
use rustmlx::json;
use rustmlx::nn::{Config, LlamaModel, Weights};
use rustmlx::{Array, Device};
use std::collections::HashMap;
use std::path::PathBuf;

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
    let d = std::env::temp_dir().join(format!("rustmlx-im-collect-{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d.join(name)
}

fn assert_imatrix_bit_eq(a: &Imatrix, b: &Imatrix) {
    assert_eq!(a.chunk_count, b.chunk_count);
    assert_eq!(a.chunk_size, b.chunk_size);
    assert_eq!(a.entries.len(), b.entries.len());
    for (k, ea) in &a.entries {
        let eb = b.entries.get(k).unwrap_or_else(|| panic!("missing entry {k}"));
        assert_eq!(ea.counts, eb.counts, "{k} count mismatch");
        assert_eq!(ea.in_sum2.len(), eb.in_sum2.len(), "{k} in_sum2 len");
        for (i, (x, y)) in ea.in_sum2.iter().zip(&eb.in_sum2).enumerate() {
            assert_eq!(x.to_bits(), y.to_bits(), "{k}[{i}] in_sum2 mismatch: {x} vs {y}");
        }
    }
}

#[test]
fn dense_collect_gpu_eq_cpu_process_output_and_serialization() {
    const D: usize = 32;
    const H: usize = 4;
    const HKV: usize = 2;
    const HD: usize = 8;
    const F: usize = 64;
    const V: usize = 48;

    let cfg_json = format!(
        r#"{{"model_type":"qwen3","hidden_size":{D},"num_hidden_layers":2,"num_attention_heads":{H},
        "num_key_value_heads":{HKV},"head_dim":{HD},"intermediate_size":{F},"vocab_size":{V},
        "rms_norm_eps":1e-6,"rope_theta":10000.0,"tie_word_embeddings":false}}"#
    );
    let cfg = Config::from_json(&json::parse(&cfg_json).unwrap()).unwrap();
    let mut rng = Rng::new(0x1234_5678);
    let mut raw: HashMap<String, (Vec<f32>, Vec<usize>)> = HashMap::new();
    let mut put = |k: &str, sh: &[usize], lo: f32, hi: f32| {
        let n: usize = sh.iter().product();
        raw.insert(k.into(), (rng.vec(n, lo, hi), sh.to_vec()));
    };
    put("model.embed_tokens.weight", &[V, D], -0.2, 0.2);
    put("model.norm.weight", &[D], 0.8, 1.2);
    put("lm_head.weight", &[V, D], -0.2, 0.2);
    for i in 0..2 {
        let p = format!("model.layers.{i}");
        put(&format!("{p}.input_layernorm.weight"), &[D], 0.8, 1.2);
        put(&format!("{p}.post_attention_layernorm.weight"), &[D], 0.8, 1.2);
        put(&format!("{p}.self_attn.q_proj.weight"), &[H * HD, D], -0.2, 0.2);
        put(&format!("{p}.self_attn.k_proj.weight"), &[HKV * HD, D], -0.2, 0.2);
        put(&format!("{p}.self_attn.v_proj.weight"), &[HKV * HD, D], -0.2, 0.2);
        put(&format!("{p}.self_attn.o_proj.weight"), &[D, H * HD], -0.2, 0.2);
        put(&format!("{p}.self_attn.q_norm.weight"), &[HD], 0.8, 1.2);
        put(&format!("{p}.self_attn.k_norm.weight"), &[HD], 0.8, 1.2);
        put(&format!("{p}.mlp.gate_proj.weight"), &[F, D], -0.2, 0.2);
        put(&format!("{p}.mlp.up_proj.weight"), &[F, D], -0.2, 0.2);
        put(&format!("{p}.mlp.down_proj.weight"), &[D, F], -0.2, 0.2);
    }
    let build = |dev: Device| {
        let map = raw
            .iter()
            .map(|(k, (v, sh))| (k.clone(), Array::from_slice(v, sh, dev).unwrap()))
            .collect();
        LlamaModel::from_weights(cfg.clone(), &Weights::from_arrays(map), dev).unwrap()
    };

    // 19 tokens with chunk_size = 6 => 3 full chunks (18 tokens), 1 trailing token dropped
    let tokens: Vec<u32> = (0..19).map(|i| ((i * 7 + 3) % V) as u32).collect();
    let opts_no_out = CollectOptions {
        chunk_size: 6,
        max_chunks: None,
        process_output: false,
        datasets: vec!["calib.txt".into()],
    };
    let cpu_im = collect_imatrix(&build(Device::Cpu), &tokens, &opts_no_out, |_, _| {}).unwrap();
    let gpu_im = collect_imatrix(&build(Device::Gpu), &tokens, &opts_no_out, |_, _| {}).unwrap();
    assert_imatrix_bit_eq(&cpu_im, &gpu_im);
    assert_eq!(cpu_im.chunk_count, 3);
    assert_eq!(cpu_im.chunk_size, 6);
    assert!(!cpu_im.entries.contains_key("output.weight"));
    assert_eq!(cpu_im.entries.len(), 2 * 7); // 7 projections per layer
    for (name, e) in &cpu_im.entries {
        assert_eq!(e.counts, vec![18], "{name}");
        assert!(e.in_sum2.iter().all(|&v| v > 0.0 && v.is_finite()), "{name}");
    }

    // With process_output = true, output.weight is also recorded and matches GPU == CPU
    let opts_out = CollectOptions { process_output: true, max_chunks: Some(2), ..opts_no_out };
    let cpu_out = collect_imatrix(&build(Device::Cpu), &tokens, &opts_out, |_, _| {}).unwrap();
    let gpu_out = collect_imatrix(&build(Device::Gpu), &tokens, &opts_out, |_, _| {}).unwrap();
    assert_imatrix_bit_eq(&cpu_out, &gpu_out);
    assert_eq!(cpu_out.chunk_count, 2);
    assert_eq!(cpu_out.entries["output.weight"].counts, vec![12]);
    assert_eq!(cpu_out.entries["output.weight"].in_sum2.len(), D);

    // .gguf and legacy .dat round-trip
    let gguf_bytes = cpu_out.to_gguf_bytes().unwrap();
    let parsed_gguf = Imatrix::from_bytes(&gguf_bytes).unwrap();
    assert_imatrix_bit_eq(&cpu_out, &parsed_gguf);

    let dat_bytes = cpu_out.to_legacy_bytes().unwrap();
    let parsed_dat = Imatrix::from_bytes(&dat_bytes).unwrap();
    assert_eq!(parsed_dat.entries.len(), cpu_out.entries.len());
    // Legacy .dat stores ncall = count / chunk_size (= 2) and values = (in_sum2 / count) * ncall,
    // so quant_weights() round-trips!
    let qw_gguf = cpu_out.quant_weights();
    let qw_dat = parsed_dat.quant_weights();
    for (k, w_g) in &qw_gguf {
        let w_d = &qw_dat[k];
        assert_eq!(w_d.len(), w_g.len());
        for (a, b) in w_g.iter().zip(w_d) {
            assert_eq!(a.to_bits(), b.to_bits(), "legacy .dat quant_weights {k}");
        }
    }
}

#[test]
fn hybrid_qwen35_collect_gpu_eq_cpu_and_tiles_ssm_out_value_heads() {
    // Hk = 2 < Hv = 4 (R = 2), Dv = 4 => value-head tiling swaps head 1 (g=0,r=1 -> slot 2)
    // and head 2 (g=1,r=0 -> slot 1)!
    const D: usize = 16;
    const H: usize = 2;
    const HKV: usize = 1;
    const HD: usize = 8;
    const F: usize = 32;
    const V: usize = 24;
    const HK: usize = 2;
    const HV: usize = 4;
    const DK: usize = 4;
    const DV: usize = 4;
    const K: usize = 4;
    const C: usize = 2 * HK * DK + HV * DV; // 16 + 16 = 32

    let cfg_json = format!(
        r#"{{"architectures":["Qwen3_5ForConditionalGeneration"],"model_type":"qwen3_5",
        "text_config":{{"model_type":"qwen3_5_text","hidden_size":{D},"num_hidden_layers":2,
        "num_attention_heads":{H},"num_key_value_heads":{HKV},"head_dim":{HD},
        "intermediate_size":{F},"vocab_size":{V},"rms_norm_eps":1e-6,"tie_word_embeddings":true,
        "rope_parameters":{{"rope_type":"default","rope_theta":10000.0,"partial_rotary_factor":0.5}},
        "layer_types":["linear_attention","full_attention"],
        "linear_conv_kernel_dim":{K},"linear_key_head_dim":{DK},"linear_num_key_heads":{HK},
        "linear_num_value_heads":{HV},"linear_value_head_dim":{DV}}}}}"#
    );
    let cfg = Config::from_json(&json::parse(&cfg_json).unwrap()).unwrap();
    let mut rng = Rng::new(0x9988_7766);
    let mut raw: HashMap<String, (Vec<f32>, Vec<usize>)> = HashMap::new();
    let mut put = |k: &str, sh: &[usize], lo: f32, hi: f32| {
        let n: usize = sh.iter().product();
        raw.insert(k.into(), (rng.vec(n, lo, hi), sh.to_vec()));
    };
    put("model.language_model.embed_tokens.weight", &[V, D], -0.3, 0.3);
    put("model.language_model.norm.weight", &[D], -0.1, 0.1);
    // Layer 0: linear attention — make in_proj_z scales distinct per value head so head 1 vs head 2
    // have clearly different activation energy entering out_proj!
    put("model.language_model.layers.0.input_layernorm.weight", &[D], -0.1, 0.1);
    put("model.language_model.layers.0.post_attention_layernorm.weight", &[D], -0.1, 0.1);
    put("model.language_model.layers.0.linear_attn.in_proj_qkv.weight", &[C, D], -0.3, 0.3);
    put("model.language_model.layers.0.linear_attn.in_proj_b.weight", &[HV, D], -0.2, 0.2);
    put("model.language_model.layers.0.linear_attn.in_proj_a.weight", &[HV, D], -0.2, 0.2);
    put("model.language_model.layers.0.linear_attn.A_log", &[HV], -1.0, 0.0);
    put("model.language_model.layers.0.linear_attn.dt_bias", &[HV], -0.2, 0.2);
    put("model.language_model.layers.0.linear_attn.conv1d.weight", &[C, 1, K], -0.3, 0.3);
    put("model.language_model.layers.0.linear_attn.norm.weight", &[DV], 0.8, 1.2);
    put("model.language_model.layers.0.linear_attn.out_proj.weight", &[D, HV * DV], -0.2, 0.2);
    put("model.language_model.layers.0.mlp.gate_proj.weight", &[F, D], -0.2, 0.2);
    put("model.language_model.layers.0.mlp.up_proj.weight", &[F, D], -0.2, 0.2);
    put("model.language_model.layers.0.mlp.down_proj.weight", &[D, F], -0.2, 0.2);
    // Layer 1: full gated attention
    put("model.language_model.layers.1.input_layernorm.weight", &[D], -0.1, 0.1);
    put("model.language_model.layers.1.post_attention_layernorm.weight", &[D], -0.1, 0.1);
    put("model.language_model.layers.1.self_attn.q_proj.weight", &[2 * H * HD, D], -0.2, 0.2);
    put("model.language_model.layers.1.self_attn.k_proj.weight", &[HKV * HD, D], -0.2, 0.2);
    put("model.language_model.layers.1.self_attn.v_proj.weight", &[HKV * HD, D], -0.2, 0.2);
    put("model.language_model.layers.1.self_attn.o_proj.weight", &[D, H * HD], -0.2, 0.2);
    put("model.language_model.layers.1.self_attn.q_norm.weight", &[HD], -0.1, 0.1);
    put("model.language_model.layers.1.self_attn.k_norm.weight", &[HD], -0.1, 0.1);
    put("model.language_model.layers.1.mlp.gate_proj.weight", &[F, D], -0.2, 0.2);
    put("model.language_model.layers.1.mlp.up_proj.weight", &[F, D], -0.2, 0.2);
    put("model.language_model.layers.1.mlp.down_proj.weight", &[D, F], -0.2, 0.2);
    let mut z_w = vec![0.0f32; (HV * DV) * D];
    for h in 0..HV {
        let scale = (h + 1) as f32 * 0.4; // head 0: 0.4, head 1: 0.8, head 2: 1.2, head 3: 1.6
        for r in (h * DV)..((h + 1) * DV) {
            for c in 0..D {
                z_w[r * D + c] = rng.f32(-scale, scale);
            }
        }
    }
    raw.insert("model.language_model.layers.0.linear_attn.in_proj_z.weight".into(), (z_w, vec![HV * DV, D]));

    let build = |dev: Device| {
        let map = raw
            .iter()
            .map(|(k, (v, sh))| (k.clone(), Array::from_slice(v, sh, dev).unwrap()))
            .collect();
        LlamaModel::from_weights(cfg.clone(), &Weights::from_arrays(map), dev).unwrap()
    };

    let tokens: Vec<u32> = (0..12).map(|i| ((i * 5 + 1) % V) as u32).collect();
    let opts = CollectOptions { chunk_size: 6, max_chunks: None, process_output: false, datasets: Vec::new() };
    let cpu_im = collect_imatrix(&build(Device::Cpu), &tokens, &opts, |_, _| {}).unwrap();
    let gpu_im = collect_imatrix(&build(Device::Gpu), &tokens, &opts, |_, _| {}).unwrap();
    assert_imatrix_bit_eq(&cpu_im, &gpu_im);

    // Split and stacked linear-attention names share identical input activations
    for (a, b) in [
        ("blk.0.attn_qkv.weight", "blk.0.attn_qkv_gate.weight"),
        ("blk.0.attn_gate.weight", "blk.0.attn_qkv_gate.weight"),
        ("blk.0.ssm_beta.weight", "blk.0.ssm_beta_alpha.weight"),
        ("blk.0.ssm_alpha.weight", "blk.0.ssm_beta_alpha.weight"),
    ] {
        assert_eq!(cpu_im.entries[a].in_sum2, cpu_im.entries[b].in_sum2);
    }

    // Verify ssm_out.weight value-head tiling: GGUF slot 2 holds HF head 1 (scale 0.8) and slot 1
    // holds HF head 2 (scale 1.2), so slot 1's energy exceeds slot 2's!
    let ssm_out = &cpu_im.entries["blk.0.ssm_out.weight"].in_sum2;
    assert_eq!(ssm_out.len(), HV * DV);
    let head_energy = |slot: usize| -> f32 { ssm_out[slot * DV..(slot + 1) * DV].iter().sum() };
    assert!(
        head_energy(1) > head_energy(2),
        "tiled slot 1 (HF head 2, scale 1.2) should exceed tiled slot 2 (HF head 1, scale 0.8): {:?}",
        (0..HV).map(head_energy).collect::<Vec<_>>()
    );
}

#[test]
fn moe_collect_gpu_eq_cpu_and_feeds_3d_gguf_quantize() {
    // 4-expert MoE with D=32, I_moe=32 (multiples of 32 for Q8_0 / Q4_0 / Q5_0 / Q5_1) + shared expert
    const D: usize = 32;
    const E: usize = 4;
    const K_TOP: usize = 2;
    const IM: usize = 32;
    const ISH: usize = 32;
    const V: usize = 32;

    let md = vec![
        ("general.architecture".to_string(), Value::String("qwen2moe".into())),
        ("general.name".into(), Value::String("tiny-moe".into())),
        ("qwen2moe.block_count".into(), Value::U32(1)),
        ("qwen2moe.context_length".into(), Value::U32(512)),
        ("qwen2moe.embedding_length".into(), Value::U32(D as u32)),
        ("qwen2moe.feed_forward_length".into(), Value::U32(IM as u32)),
        ("qwen2moe.attention.head_count".into(), Value::U32(4)),
        ("qwen2moe.attention.head_count_kv".into(), Value::U32(2)),
        ("qwen2moe.rope.freq_base".into(), Value::F32(10000.0)),
        ("qwen2moe.attention.layer_norm_rms_epsilon".into(), Value::F32(1e-6)),
        ("qwen2moe.expert_count".into(), Value::U32(E as u32)),
        ("qwen2moe.expert_used_count".into(), Value::U32(K_TOP as u32)),
        ("qwen2moe.expert_feed_forward_length".into(), Value::U32(IM as u32)),
        ("qwen2moe.expert_shared_feed_forward_length".into(), Value::U32(ISH as u32)),
        ("general.file_type".into(), Value::U32(0)),
        ("tokenizer.ggml.model".into(), Value::String("gpt2".into())),
    ];

    let mut rng = Rng::new(0x4242_1337);
    let mut specs = Vec::new();
    let mut datas = Vec::new();
    let mut add = |name: &str, dims: Vec<usize>, lo: f32, hi: f32| {
        let n: usize = dims.iter().product();
        datas.push(rng.vec(n, lo, hi));
        specs.push(TensorSpec { name: name.into(), ty: GgmlType::F32, dims });
    };
    add("token_embd.weight", vec![D, V], -0.3, 0.3);
    add("output_norm.weight", vec![D], 0.8, 1.2);
    add("output.weight", vec![D, V], -0.3, 0.3);
    add("blk.0.attn_norm.weight", vec![D], 0.8, 1.2);
    add("blk.0.attn_q.weight", vec![D, D], -0.3, 0.3);
    add("blk.0.attn_k.weight", vec![D, D / 2], -0.3, 0.3);
    add("blk.0.attn_v.weight", vec![D, D / 2], -0.3, 0.3);
    add("blk.0.attn_output.weight", vec![D, D], -0.3, 0.3);
    add("blk.0.ffn_norm.weight", vec![D], 0.8, 1.2);
    add("blk.0.ffn_gate_inp.weight", vec![D, E], -0.5, 0.5);
    add("blk.0.ffn_gate_exps.weight", vec![D, IM, E], -0.3, 0.3);
    add("blk.0.ffn_up_exps.weight", vec![D, IM, E], -0.3, 0.3);
    add("blk.0.ffn_down_exps.weight", vec![IM, D, E], -0.3, 0.3);
    add("blk.0.ffn_gate_inp_shexp.weight", vec![D], -0.3, 0.3);
    add("blk.0.ffn_gate_shexp.weight", vec![D, ISH], -0.3, 0.3);
    add("blk.0.ffn_up_shexp.weight", vec![D, ISH], -0.3, 0.3);
    add("blk.0.ffn_down_shexp.weight", vec![ISH, D], -0.3, 0.3);

    let src = tmp("moe-src.gguf");
    {
        let mut f = std::fs::File::create(&src).unwrap();
        let mut w = GgufWriter::new(&mut f, &md, specs).unwrap();
        for d in &datas {
            let b: Vec<u8> = d.iter().flat_map(|v| v.to_le_bytes()).collect();
            w.write_tensor(&b).unwrap();
        }
        w.finish().unwrap();
    }

    let m_cpu = Gguf::open(&src, Device::Cpu).unwrap().load_model().unwrap();
    let m_gpu = Gguf::open(&src, Device::Gpu).unwrap().load_model().unwrap();
    let tokens: Vec<u32> = (0..16).map(|i| ((i * 3 + 2) % V) as u32).collect();
    let opts = CollectOptions {
        chunk_size: 8,
        max_chunks: None,
        process_output: true,
        datasets: vec!["moe_calib.txt".into()],
    };
    let cpu_im = collect_imatrix(&m_cpu, &tokens, &opts, |_, _| {}).unwrap();
    let gpu_im = collect_imatrix(&m_gpu, &tokens, &opts, |_, _| {}).unwrap();
    assert_imatrix_bit_eq(&cpu_im, &gpu_im);

    // Check 3-D expert entry shapes and counts: sum(counts) == 16 * K_TOP == 32
    for ex_name in [
        "blk.0.ffn_gate_exps.weight",
        "blk.0.ffn_up_exps.weight",
        "blk.0.ffn_down_exps.weight",
    ] {
        let e = &cpu_im.entries[ex_name];
        assert_eq!(e.counts.len(), E, "{ex_name}");
        assert_eq!(e.in_sum2.len(), E * D, "{ex_name}");
        let total_dispatched: i64 = e.counts.iter().sum();
        assert_eq!(total_dispatched, (16 * K_TOP) as i64, "{ex_name}");
        for exp_id in 0..E {
            let slice = &e.in_sum2[exp_id * D..(exp_id + 1) * D];
            if e.counts[exp_id] == 0 {
                assert!(slice.iter().all(|&v| v == 0.0));
            } else {
                assert!(slice.iter().any(|&v| v > 0.0));
            }
        }
    }
    assert_eq!(cpu_im.entries["blk.0.ffn_down_shexp.weight"].counts, vec![16]);
    assert_eq!(cpu_im.entries["blk.0.ffn_gate_shexp.weight"].counts, vec![16]);
    assert!(!cpu_im.entries.contains_key("blk.0.ffn_gate_inp_shexp.weight"));

    // Write imatrix to .gguf and quantize the 3-D MoE GGUF with Q5_1 and Q4_0!
    let im_path = tmp("moe-imatrix.gguf");
    std::fs::write(&im_path, cpu_im.to_gguf_bytes().unwrap()).unwrap();
    let qim = QuantImatrix::open(&im_path).unwrap();
    for qt in [QuantType::Q5_1, QuantType::Q4_0] {
        let q_out = tmp(&format!("moe-{qt:?}.gguf"));
        let rep = quantize_gguf(
            &src,
            &q_out,
            qt,
            &QuantizeOptions { threads: 2, imatrix: Some(qim.clone()) },
        )
        .unwrap();
        for ex_name in [
            "blk.0.ffn_gate_exps.weight",
            "blk.0.ffn_up_exps.weight",
            "blk.0.ffn_down_exps.weight",
        ] {
            let r = rep.iter().find(|r| r.name == ex_name).unwrap();
            assert!(r.imatrix, "{qt:?} {ex_name} should use 3-D per-expert imatrix weights");
        }
        // ffn_gate_inp_shexp and ffn_gate_inp stay F32
        let g = Gguf::open(&q_out, Device::Cpu).unwrap();
        assert_eq!(g.info("blk.0.ffn_gate_inp.weight").unwrap().ty, GgmlType::F32);
        assert_eq!(g.info("blk.0.ffn_gate_inp_shexp.weight").unwrap().ty, GgmlType::F32);
        // Quantised MoE loads and satisfies GPU == CPU 0-ULP!
        let qm_cpu = g.load_model().unwrap();
        let qm_gpu = Gguf::open(&q_out, Device::Gpu).unwrap().load_model().unwrap();
        let l_cpu = qm_cpu.forward(&tokens[..6], &mut qm_cpu.new_cache(), false).unwrap().to_vec().unwrap();
        let l_gpu = qm_gpu.forward(&tokens[..6], &mut qm_gpu.new_cache(), false).unwrap().to_vec().unwrap();
        assert!(l_cpu.iter().zip(&l_gpu).all(|(a, b)| a.to_bits() == b.to_bits()), "{qt:?}: GPU != CPU");
    }
}


#[test]
fn review_regressions_overflow_dims_nonfinite_and_atomic_chunk_checks() {
    use rustmlx::imatrix::{ImatrixCollector, ImatrixEntry, ImatrixFormat};
    use rustmlx::steer::{PositionTarget, ResidualSteer, SteerOp};

    // 1. Crafted GGUF imatrix with 0-byte `[1 << 33, 1 << 32, 0]` dimensions must fail closed
    // with Error::Format rather than overflowing `dims.iter().product()` in debug builds.
    let md = vec![("general.type".to_string(), Value::String("imatrix".into()))];
    let marker_a = 0x1122_3344usize;
    let marker_b = 0x5566_7788usize;
    let specs = vec![
        TensorSpec { name: "blk.0.attn_q.weight.in_sum2".into(), ty: GgmlType::F32, dims: vec![marker_a, marker_b, 0] },
        TensorSpec { name: "blk.0.attn_q.weight.counts".into(), ty: GgmlType::F32, dims: vec![1, 1, 0] },
    ];
    let mut buf = Vec::new();
    {
        let mut w = GgufWriter::new(&mut buf, &md, specs).unwrap();
        w.write_tensor(&[]).unwrap();
        w.write_tensor(&[]).unwrap();
        w.finish().unwrap();
    }
    let mut needle = [0u8; 16];
    needle[..8].copy_from_slice(&(marker_a as u64).to_le_bytes());
    needle[8..].copy_from_slice(&(marker_b as u64).to_le_bytes());
    let pos = buf.windows(16).position(|w| w == needle).unwrap();
    buf[pos..pos + 8].copy_from_slice(&(1u64 << 33).to_le_bytes());
    buf[pos + 8..pos + 16].copy_from_slice(&(1u64 << 32).to_le_bytes());
    assert!(matches!(Imatrix::from_bytes(&buf), Err(rustmlx::Error::Format(_))));

    // 2. Non-finite in_sum2 rejected by both to_gguf_bytes and to_legacy_bytes
    let mut bad_entries = std::collections::BTreeMap::new();
    bad_entries.insert(
        "blk.0.attn_q.weight".into(),
        ImatrixEntry { in_sum2: vec![1.0, f32::NAN], counts: vec![4], in_sum: None },
    );
    let bad_im = Imatrix { format: ImatrixFormat::Gguf, entries: bad_entries, datasets: vec![], chunk_count: 1, chunk_size: 4 };
    assert!(bad_im.to_gguf_bytes().is_err());
    assert!(bad_im.to_legacy_bytes().is_err());

    // 3. ImatrixCollector::collect_chunk re-validates model.steer and stays atomic on error
    const D: usize = 8;
    const V: usize = 16;
    let cfg_json = format!(
        r#"{{"model_type":"qwen3","hidden_size":{D},"num_hidden_layers":1,"num_attention_heads":2,
        "num_key_value_heads":2,"head_dim":4,"intermediate_size":16,"vocab_size":{V},
        "rms_norm_eps":1e-6,"rope_theta":10000.0,"tie_word_embeddings":true}}"#
    );
    let cfg = Config::from_json(&json::parse(&cfg_json).unwrap()).unwrap();
    let mut map = HashMap::new();
    for (k, sh) in [
        ("model.embed_tokens.weight", &[V, D][..]),
        ("model.norm.weight", &[D]),
        ("model.layers.0.input_layernorm.weight", &[D]),
        ("model.layers.0.post_attention_layernorm.weight", &[D]),
        ("model.layers.0.self_attn.q_proj.weight", &[D, D]),
        ("model.layers.0.self_attn.k_proj.weight", &[D, D]),
        ("model.layers.0.self_attn.v_proj.weight", &[D, D]),
        ("model.layers.0.self_attn.o_proj.weight", &[D, D]),
        ("model.layers.0.self_attn.q_norm.weight", &[4]),
        ("model.layers.0.self_attn.k_norm.weight", &[4]),
        ("model.layers.0.mlp.gate_proj.weight", &[16, D]),
        ("model.layers.0.mlp.up_proj.weight", &[16, D]),
        ("model.layers.0.mlp.down_proj.weight", &[D, 16]),
    ] {
        let n: usize = sh.iter().product();
        map.insert(k.to_string(), Array::from_slice(&vec![0.1f32; n], sh, Device::Cpu).unwrap());
    }
    let mut m = LlamaModel::from_weights(cfg, &Weights::from_arrays(map), Device::Cpu).unwrap();
    let opts = CollectOptions { chunk_size: 4, ..Default::default() };
    let mut col = ImatrixCollector::new(&m, &opts).unwrap();
    col.collect_chunk(&m, &[1, 2, 3, 4]).unwrap();
    assert_eq!(col.chunk_count(), 1);
    let tgt = Array::from_slice(&[0.0f32; D], &[D], Device::Cpu).unwrap();
    m.steer = Some(ResidualSteer::new(0, PositionTarget::LastInCall, SteerOp::BlendTarget { target: tgt, alpha: 0.5 }).unwrap());
    assert!(col.collect_chunk(&m, &[1, 2, 3, 4]).is_err());
    assert_eq!(col.chunk_count(), 1);
}
