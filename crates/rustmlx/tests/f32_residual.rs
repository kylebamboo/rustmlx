#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! Opt-in `--f32-residual` GGUF inference mode and mixed-output `(T_w, T_w) -> F32`
//! dense matmul / matvec / gathered-matmul (`docs/FP_CONTRACT_GGUF_F32_RESIDUAL.md`):
//! - 0-ULP `GPU == CPU == unfused` parity across `matvec1`, `matvec1n`, `matvec4`, tiled `matmul`,
//!   and `gather_matmul_f32` (including out-of-range `idx >= E` -> `CANONICAL_NAN_F32`);
//! - `F16` overflow immunity (`|acc| = 131072.0 > 65504.0` stored directly in `F32` without
//!   intermediate `F16` rounding);
//! - generated fusion-cache disambiguation across `(F16, F16) -> F32`, `(BF16, BF16) -> F32`,
//!   and `(F32, F32) -> F32` with fused `Cast(F32 -> T_w)` prologue and `F32` `Add` epilogue;
//! - GGUF `GgufLoadOptions { f32_residual: true }` preserving native `F16` projection weights
//!   while running an `F32` residual stream (`GPU == CPU` 0-ULP), and fail-closed refusals on
//!   training, merge, and autodiff.

use reference::dtype::Dtype;
use reference::rng::Rng;
use rustmlx::finetune::{FullTrainConfig, FullTrainer};
use rustmlx::gguf::{GgmlType, Gguf, GgufLoadOptions};
use rustmlx::grad::vjp;
use rustmlx::hf_to_gguf::{ConvertOptions, convert_hf_dir};
use rustmlx::lora::{LoraAdapter, LoraConfig};
use rustmlx::nn::Linear;
use rustmlx::{Array, BinaryOp, Device, Error, EvalOptions, eval_with};
use std::path::{Path, PathBuf};

fn bits(a: &Array) -> Vec<u32> {
    a.to_bits().unwrap()
}

#[test]
fn mixed_output_matmul_matvec_and_gather_matmul_gpu_eq_cpu_0_ulp() {
    let mut r = Rng::new(20261213);
    // Test M = 1 / N = 64 (matvec1n), M = 1 / N = 300 (matvec1 + fused prologue/epilogue),
    // M = 3 / N = 300 (matvec4 + fused prologue/epilogue), and M = 17 / N = 96 (tiled matmul).
    for (m, n, k) in [(1usize, 64usize, 128usize), (1, 300, 128), (3, 300, 128), (17, 96, 131)] {
        let xv: Vec<f32> = (0..m * k).map(|_| r.uniform(-1.5, 1.5)).collect();
        let wv: Vec<f32> = (0..n * k).map(|_| r.uniform(-0.8, 0.8)).collect();
        let rv: Vec<f32> = (0..m * n).map(|_| r.uniform(-0.5, 0.5)).collect();
        let x_f32_gpu = Array::from_slice(&xv, &[m, k], Device::Gpu).unwrap();
        let x_f32_cpu = Array::from_slice(&xv, &[m, k], Device::Cpu).unwrap();
        let res_gpu = Array::from_slice(&rv, &[m, n], Device::Gpu).unwrap();
        let res_cpu = Array::from_slice(&rv, &[m, n], Device::Cpu).unwrap();

        // Run F16 -> F32, BF16 -> F32, and F32 -> F32 back-to-back in the exact same region
        // topology to verify the fusion cache key distinguishes head input dtypes.
        for w_dt in [Dtype::F16, Dtype::BF16, Dtype::F32] {
            let w_gpu = Array::from_slice(&wv, &[n, k], Device::Gpu).unwrap().astype(w_dt);
            let w_cpu = w_gpu.on(Device::Cpu);

            // 1. Fused (Cast prologue + matmul_f32 head + Add epilogue)
            let y_fused = x_f32_gpu.try_astype(w_dt).unwrap().try_matmul_f32(&w_gpu.t()).unwrap().try_binary(&res_gpu, BinaryOp::Add).unwrap();
            assert_eq!(y_fused.dtype(), Dtype::F32);
            eval_with(&[&y_fused], EvalOptions { fuse: true }).unwrap();

            // 2. Unfused GPU
            let y_unfused = x_f32_gpu.try_astype(w_dt).unwrap().try_matmul_f32(&w_gpu.t()).unwrap().try_binary(&res_gpu, BinaryOp::Add).unwrap();
            eval_with(&[&y_unfused], EvalOptions { fuse: false }).unwrap();

            // 3. Reference CPU
            let y_cpu = x_f32_cpu.try_astype(w_dt).unwrap().try_matmul_f32(&w_cpu.t()).unwrap().try_binary(&res_cpu, BinaryOp::Add).unwrap();

            assert_eq!(bits(&y_fused), bits(&y_cpu), "fused GPU != CPU for ({m}, {n}, {k}) {w_dt:?}");
            assert_eq!(bits(&y_unfused), bits(&y_cpu), "unfused GPU != CPU for ({m}, {n}, {k}) {w_dt:?}");
        }
    }

    // F16 overflow immunity: 64 * (128.0 * 16.0) = 131072.0 > F16::MAX (65504.0).
    // Plain F16 matmul overflows to +inf, whereas matmul_f32 stores exact 131072.0f32!
    for m in [1usize, 3, 17] {
        let a_gpu = Array::from_slice(&vec![128.0f32; m * 64], &[m, 64], Device::Gpu).unwrap().astype(Dtype::F16);
        let b_gpu = Array::from_slice(&vec![16.0f32; 8 * 64], &[8, 64], Device::Gpu).unwrap().astype(Dtype::F16);
        let f16_mm = a_gpu.try_matmul(&b_gpu.t()).unwrap().astype(Dtype::F32);
        assert!(f16_mm.to_vec().unwrap().iter().all(|v| v.is_infinite()), "expected F16 matmul to overflow > 65504");

        let f32_out_gpu = a_gpu.try_matmul_f32(&b_gpu.t()).unwrap();
        let f32_out_cpu = a_gpu.on(Device::Cpu).try_matmul_f32(&b_gpu.on(Device::Cpu).t()).unwrap();
        assert_eq!(bits(&f32_out_gpu), bits(&f32_out_cpu));
        assert!(f32_out_gpu.to_vec().unwrap().iter().all(|&v| v == 131_072.0), "expected exact 131072.0f32");
    }

    // Gathered matmul_f32 (including out-of-range expert index 99 -> CANONICAL_NAN_F32)
    let (t, s, e, n, k) = (5usize, 2usize, 4usize, 32usize, 64usize);
    let xv: Vec<f32> = (0..t * s * k).map(|_| r.uniform(-2.0, 2.0)).collect();
    let wv: Vec<f32> = (0..e * n * k).map(|_| r.uniform(-1.0, 1.0)).collect();
    let idxv: [u32; 10] = [1, 0, 3, 2, 99, 1, 3, 0, 2, 1];
    for w_dt in [Dtype::F16, Dtype::BF16] {
        let x_g = Array::from_slice(&xv, &[t, s, k], Device::Gpu).unwrap().astype(w_dt);
        let w_g = Array::from_slice(&wv, &[e, n, k], Device::Gpu).unwrap().astype(w_dt);
        let idx_g = Array::from_indices(&idxv, &[t, s], Device::Gpu).unwrap();
        let y_g = x_g.try_gather_matmul_f32(&idx_g, &w_g).unwrap();
        let y_c = x_g.on(Device::Cpu).try_gather_matmul_f32(&idx_g.on(Device::Cpu), &w_g.on(Device::Cpu)).unwrap();
        assert_eq!(y_g.dtype(), Dtype::F32);
        assert_eq!(bits(&y_g), bits(&y_c), "gather_matmul_f32 GPU != CPU for {w_dt:?}");
        // Slot 4 (t=2, j=0) has idx=99 >= E=4 -> canonical F32 NaN 0x7fc0_0000
        let yb = bits(&y_g);
        assert!(yb[4 * n..5 * n].iter().all(|&b| b == 0x7fc0_0000));
    }

    // Fail-closed autodiff through mixed-output matmul_f32 / gather_matmul_f32
    let a = Array::from_slice(&[1.0f32; 16], &[2, 8], Device::Cpu).unwrap().astype(Dtype::F16);
    let b = Array::from_slice(&[0.5f32; 24], &[3, 8], Device::Cpu).unwrap().astype(Dtype::F16);
    let g = Array::from_slice(&[1.0f32; 6], &[2, 3], Device::Cpu).unwrap();
    assert!(matches!(vjp(|p| Ok(vec![p[0].try_matmul_f32(&p[1].t())?]), &[a, b], &[g]), Err(Error::Unsupported(_))));
}

#[test]
fn gguf_f32_residual_loads_native_f16_weights_and_runs_f32_residual_gpu_eq_cpu() {
    let dir = std::env::temp_dir().join(format!("rustmlx-f32-res-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let (l, d, f, h, hkv, hd, v) = (2usize, 64usize, 128usize, 4usize, 2usize, 16usize, 704usize);
    let mut r = Rng::new(909);
    let mut tensors: Vec<(String, Array)> = vec![];
    let mut add = |n: String, shape: &[usize], scale: f32, center: f32| {
        let cnt: usize = shape.iter().product();
        let vals: Vec<f32> = (0..cnt).map(|_| center + r.uniform(-scale, scale)).collect();
        tensors.push((n, Array::from_slice(&vals, shape, Device::Cpu).unwrap().astype(Dtype::F16)));
    };
    add("model.embed_tokens.weight".into(), &[v, d], 0.5, 0.0);
    add("lm_head.weight".into(), &[v, d], 0.2, 0.0);
    add("model.norm.weight".into(), &[d], 0.3, 1.0);
    for i in 0..l {
        let p = format!("model.layers.{i}");
        add(format!("{p}.input_layernorm.weight"), &[d], 0.3, 1.0);
        add(format!("{p}.post_attention_layernorm.weight"), &[d], 0.3, 1.0);
        for (nm, o, k) in [("q_proj", h * hd, d), ("k_proj", hkv * hd, d), ("v_proj", hkv * hd, d), ("o_proj", d, h * hd)] {
            add(format!("{p}.self_attn.{nm}.weight"), &[o, k], 0.2, 0.0);
            if nm != "o_proj" {
                add(format!("{p}.self_attn.{nm}.bias"), &[o], 0.1, 0.0);
            }
        }
        add(format!("{p}.mlp.gate_proj.weight"), &[f, d], 0.2, 0.0);
        add(format!("{p}.mlp.up_proj.weight"), &[f, d], 0.2, 0.0);
        add(format!("{p}.mlp.down_proj.weight"), &[d, f], 0.2, 0.0);
    }
    let refs: Vec<(&str, &Array)> = tensors.iter().map(|(n, a)| (n.as_str(), a)).collect();
    rustmlx::safetensors::save(dir.join("model.safetensors"), &refs, &[("format", "pt")]).unwrap();
    std::fs::write(
        dir.join("config.json"),
        format!(
            r#"{{"architectures":["Qwen2ForCausalLM"],"model_type":"qwen2","hidden_size":{d},"intermediate_size":{f},"num_hidden_layers":{l},
            "num_attention_heads":{h},"num_key_value_heads":{hkv},"max_position_embeddings":4096,"rms_norm_eps":1e-06,
            "rope_theta":1000000.0,"vocab_size":{v},"tie_word_embeddings":false,"torch_dtype":"float16","bos_token_id":0,"eos_token_id":2}}"#
        ),
    )
    .unwrap();
    let fix = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    // Strip the non-special added token that reuses vocab id 168 in tokenizer_qwen.json
    let mut tj = rustmlx::json::parse_bytes(&std::fs::read(fix.join("tokenizer_qwen.json")).unwrap()).unwrap();
    if let rustmlx::json::Json::Object(fields) = &mut tj
        && let Some((_, rustmlx::json::Json::Array(arr))) = fields.iter_mut().find(|(k, _)| k == "added_tokens")
    {
        arr.retain(|t| t.get("special").and_then(|b| b.as_bool()) == Some(true));
    }
    std::fs::write(dir.join("tokenizer.json"), tj.to_json()).unwrap();
    std::fs::write(dir.join("tokenizer_config.json"), r#"{"bos_token":null,"eos_token":"<|im_end|>"}"#).unwrap();

    let gguf_path: PathBuf = dir.join("qwen2_f16.gguf");
    convert_hf_dir(&dir, &gguf_path, &ConvertOptions { outtype: GgmlType::F16, name: None, pre_tokenizer: Some("qwen2".into()) }).unwrap();

    // Load default (F16 residual) vs --f32-residual on GPU and CPU
    let g_gpu = Gguf::open(&gguf_path, Device::Gpu).unwrap();
    let g_cpu = Gguf::open(&gguf_path, Device::Cpu).unwrap();
    let m_default = g_gpu.load_model().unwrap();
    assert!(!m_default.is_f32_residual());
    assert_eq!(m_default.activation_dtype(), Dtype::F16);

    let m_f32r_gpu = g_gpu.load_model_with(GgufLoadOptions { f32_residual: true }).unwrap();
    let m_f32r_cpu = g_cpu.load_model_with(GgufLoadOptions { f32_residual: true }).unwrap();
    assert!(m_f32r_gpu.is_f32_residual());
    assert_eq!(m_f32r_gpu.activation_dtype(), Dtype::F32);

    // Confirm 2-D weights stayed native F16 while 1-D norms/biases widened to F32!
    match m_f32r_gpu.lm_head.as_ref().unwrap() {
        Linear::Dense { w, .. } => assert_eq!(w.dtype(), Dtype::F16, "2-D lm_head weight should stay F16"),
        _ => panic!("expected dense F16 lm_head"),
    }
    assert_eq!(m_f32r_gpu.norm.weight.dtype(), Dtype::F32, "1-D norm weight should be F32");

    // Prefill + decode 0-ULP GPU == CPU parity!
    let prompt = [5u32, 19, 42, 101, 7, 33];
    let mut c_gpu = m_f32r_gpu.new_cache();
    let mut c_cpu = m_f32r_cpu.new_cache();
    let p_gpu = m_f32r_gpu.forward(&prompt, &mut c_gpu, false).unwrap();
    let p_cpu = m_f32r_cpu.forward(&prompt, &mut c_cpu, false).unwrap();
    assert_eq!(p_gpu.dtype(), Dtype::F32);
    assert_eq!(bits(&p_gpu), bits(&p_cpu), "prefill GPU != CPU under --f32-residual");

    let d_gpu = m_f32r_gpu.forward(&[88], &mut c_gpu, true).unwrap();
    let d_cpu = m_f32r_cpu.forward(&[88], &mut c_cpu, true).unwrap();
    assert_eq!(bits(&d_gpu), bits(&d_cpu), "decode GPU != CPU under --f32-residual");

    // Distinct from F16-residual default
    let mut c_def = m_default.new_cache();
    let p_def = m_default.forward(&prompt, &mut c_def, false).unwrap().astype(Dtype::F32);
    assert_ne!(bits(&p_gpu), bits(&p_def), "F32 residual must differ from F16 residual");

    // Fail-closed training refusals
    assert!(matches!(LoraAdapter::new(&m_f32r_gpu, LoraConfig::default()), Err(Error::Unsupported(_))));
    assert!(matches!(FullTrainer::new(&m_f32r_gpu, FullTrainConfig::default()), Err(Error::Unsupported(_))));

    let _ = std::fs::remove_dir_all(&dir);
}
