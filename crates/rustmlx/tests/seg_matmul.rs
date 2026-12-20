#![allow(clippy::unwrap_used, clippy::expect_used)]
//! Bit-exactness, schedule, fusion, and model tests for opt-in dense split-K matmul
//! (`MatmulImpl::SplitK`, `Prim::SegMatmul`, `Prim::GatherSegMatmul`;
//! `docs/FP_CONTRACT_DENSE_SPLIT_K.md`).

use reference::rng::Rng;
use rustmlx::finetune::{FullTrainConfig, FullTrainer};
use rustmlx::grad::value_and_grad;
use rustmlx::lora::{LoraAdapter, LoraConfig, LoraTrainer};
use rustmlx::moe::MoeConfig;
use rustmlx::nn::{Config, LlamaModel, Weights};
use rustmlx::{Array, BinaryOp, Device, Dtype, EvalOptions, MatmulImpl};

fn rand_vec(r: &mut Rng, len: usize, scale: f32) -> Vec<f32> {
    (0..len).map(|_| r.uniform(-scale, scale)).collect()
}

#[test]
fn seg_matmul_shapes_layouts_dtypes_and_empty_k() {
    let mut r = Rng::new(0x5e60_0001);
    // K = 0: empty contraction produces +0.0 (sign bit 0) across all schedules and dtypes
    for dt in [Dtype::F32, Dtype::BF16, Dtype::F16] {
        for m in [1, 3, 17, 200] {
            let run = |d: Device| {
                let a = Array::from_slice(&[], &[m, 0], d).unwrap().astype(dt);
                let b = Array::from_slice(&[], &[0, 35], d).unwrap().astype(dt);
                a.seg_matmul(&b).to_bits().unwrap()
            };
            let (gpu, cpu) = (run(Device::Gpu), run(Device::Cpu));
            assert_eq!(gpu, cpu, "K=0 m={m} {dt:?}");
            assert!(gpu.iter().all(|&w| w == 0), "K=0 must produce +0.0 bits, got {:?}", &gpu[..gpu.len().min(4)]);
        }
    }

    // K <= 256: seg_matmul == matmul bit-for-bit; K > 256: GPU == CPU across M = 1..200 and NT/NN/strided
    for dt in [Dtype::F32, Dtype::BF16, Dtype::F16] {
        for k in [1, 3, 15, 16, 17, 31, 32, 33, 255, 256, 257, 512, 700, 1024] {
            for m in [1, 2, 4, 5, 40, 200] {
                if m == 200 && k != 700 {
                    continue;
                }
                let n = if k % 2 == 0 { 64 } else { 37 };
                let av = rand_vec(&mut r, m * k, 2.0);
                let bv = rand_vec(&mut r, n * k, 2.0);
                // NT layout (`kvec` when aligned, scalar when odd K)
                let run_nt = |d: Device| {
                    let a = Array::from_slice(&av, &[m, k], d).unwrap().astype(dt);
                    let w = Array::from_slice(&bv, &[n, k], d).unwrap().astype(dt);
                    a.seg_matmul(&w.t()).to_bits().unwrap()
                };
                let (g_nt, c_nt) = (run_nt(Device::Gpu), run_nt(Device::Cpu));
                assert_eq!(g_nt, c_nt, "NT {dt:?} m={m} n={n} k={k}");
                if k <= 256 {
                    let exact = Array::from_slice(&av, &[m, k], Device::Gpu)
                        .unwrap()
                        .astype(dt)
                        .matmul(&Array::from_slice(&bv, &[n, k], Device::Gpu).unwrap().astype(dt).t())
                        .to_bits()
                        .unwrap();
                    assert_eq!(g_nt, exact, "K<=256 must match exact matmul ({dt:?} m={m} k={k})");
                }
                // NN layout (`nvec` when N % V == 0, scalar otherwise)
                if m <= 40 && (k == 33 || k == 257 || k == 512) {
                    let run_nn = |d: Device| {
                        let a = Array::from_slice(&av, &[m, k], d).unwrap().astype(dt);
                        let b = Array::from_slice(&bv, &[k, n], d).unwrap().astype(dt);
                        a.seg_matmul(&b).to_bits().unwrap()
                    };
                    assert_eq!(run_nn(Device::Gpu), run_nn(Device::Cpu), "NN {dt:?} m={m} n={n} k={k}");
                }
            }
        }
    }

    // Strided / sliced / batched / broadcast views + transposed A
    let k = 530;
    let av = rand_vec(&mut r, 2 * 6 * (k + 6), 3.0);
    let bv = rand_vec(&mut r, 2 * 48 * (k + 4), 3.0);
    for dt in [Dtype::F32, Dtype::BF16] {
        let run_sliced = |d: Device| {
            let a = Array::from_slice(&av, &[2, 6, k + 6], d).unwrap().astype(dt).try_slice(1, 1, 4).unwrap().try_slice(2, 3, 3 + k).unwrap();
            let b = Array::from_slice(&bv[..48 * (k + 4)], &[1, 48, k + 4], d).unwrap().astype(dt).try_slice(1, 3, 40).unwrap().try_slice(2, 1, 1 + k).unwrap().try_transpose(&[0, 2, 1]).unwrap();
            a.seg_matmul(&b).to_bits().unwrap()
        };
        assert_eq!(run_sliced(Device::Gpu), run_sliced(Device::Cpu), "strided batched {dt:?}");
    }
}

#[test]
fn seg_matmul_order_sensitive_differs_from_exact_and_matches_cpu() {
    // At K = 513: segment 0 has 1e8, segment 1 has 4 + 4 = 8, segment 2 has -1e8.
    // Single chain (`Exact`): ((1e8 + 4) + 4) - 1e8 = 0.0; segmented (`SplitK`): (1e8 + 8) - 1e8 = 8.0.
    let k = 513;
    let mut x = vec![0.0f32; 2 * k];
    x[0] = 1e8;
    x[256] = 4.0;
    x[257] = 4.0;
    x[512] = -1e8;
    x[k] = 1e8;
    x[k + 256] = -1e8;
    x[k + 512] = 4.0;
    let w = vec![1.0f32; 5 * k];
    for m in [1, 2, 8] {
        let mut xm = vec![0.0f32; m * k];
        for r in 0..m {
            xm[r * k..(r + 1) * k].copy_from_slice(&x[(r % 2) * k..((r % 2) + 1) * k]);
        }
        let seg_gpu = Array::from_slice(&xm, &[m, k], Device::Gpu).unwrap().seg_matmul(&Array::from_slice(&w, &[5, k], Device::Gpu).unwrap().t()).to_vec().unwrap();
        let seg_cpu = Array::from_slice(&xm, &[m, k], Device::Cpu).unwrap().seg_matmul(&Array::from_slice(&w, &[5, k], Device::Cpu).unwrap().t()).to_vec().unwrap();
        let ex_gpu = Array::from_slice(&xm, &[m, k], Device::Gpu).unwrap().matmul(&Array::from_slice(&w, &[5, k], Device::Gpu).unwrap().t()).to_vec().unwrap();
        assert_eq!(seg_gpu, seg_cpu, "m={m}");
        assert_eq!(seg_gpu[0], 8.0, "m={m} row 0");
        assert_eq!(ex_gpu[0], 0.0, "m={m} exact row 0");
    }
}

#[test]
fn seg_matmul_f32_mixed_output_and_fusion() {
    let mut r = Rng::new(0x5e60_0002);
    let k = 600;
    let n = 40;
    // F16 overflow guard (> 65504 preserved in F32 output) + prologue/epilogue fusion
    for dt in [Dtype::F16, Dtype::BF16, Dtype::F32] {
        for m in [1, 3, 20] {
            let xv = rand_vec(&mut r, m * k, 12.0);
            let wv = rand_vec(&mut r, n * k, 12.0);
            let resv = rand_vec(&mut r, m * n, 5.0);
            let biasv = rand_vec(&mut r, n, 1.0);
            let build = |d: Device| {
                let x32 = Array::from_slice(&xv, &[m, k], d).unwrap();
                let scale = Array::scalar(1.5, d).unwrap();
                let x_scaled = x32.try_binary(&scale, BinaryOp::Mul).unwrap();
                let x_cast = x_scaled.astype(dt);
                let w = Array::from_slice(&wv, &[n, k], d).unwrap().astype(dt);
                let res = Array::from_slice(&resv, &[m, n], d).unwrap();
                let bias = Array::from_slice(&biasv, &[1, n], d).unwrap();
                let mm = x_cast.try_seg_matmul_f32(&w.t()).unwrap();
                let out = mm.try_binary(&bias, BinaryOp::Add).unwrap().try_binary(&res, BinaryOp::Add).unwrap();
                (x_cast, out)
            };
            let (xc_cpu, out_cpu) = build(Device::Cpu);
            rustmlx::eval(&[&xc_cpu, &out_cpu]).unwrap();
            let (xc_unf, out_unf) = build(Device::Gpu);
            rustmlx::eval_with(&[&xc_unf, &out_unf], EvalOptions { fuse: false }).unwrap();
            let (xc_fus, out_fus) = build(Device::Gpu);
            rustmlx::eval_with(&[&xc_fus, &out_fus], EvalOptions { fuse: true }).unwrap();
            assert_eq!(out_fus.to_bits().unwrap(), out_cpu.to_bits().unwrap(), "fused != cpu ({dt:?} m={m})");
            assert_eq!(out_unf.to_bits().unwrap(), out_cpu.to_bits().unwrap(), "unfused != cpu ({dt:?} m={m})");
            assert_eq!(xc_fus.to_bits().unwrap(), xc_cpu.to_bits().unwrap(), "materialised prologue != cpu ({dt:?} m={m})");
        }
    }
}

#[test]
fn gather_seg_matmul_schedules_mixed_output_and_oob_nan() {
    let mut r = Rng::new(0x5e60_0003);
    let (e, n, k, slots) = (3usize, 36usize, 540usize, 2usize);
    let wv = rand_vec(&mut r, e * n * k, 4.0);
    for dt in [Dtype::F32, Dtype::BF16, Dtype::F16] {
        // t = 3 (6 rows: gather_seg_matvec), t = 24 (48 rows: gather_seg_matmul_small), t = 100 (200 rows: gather_seg_matmul)
        for t in [3usize, 24, 100] {
            let xv = rand_vec(&mut r, t * slots * k, 4.0);
            let mut idx: Vec<u32> = (0..t * slots).map(|i| (i % e) as u32).collect();
            idx[1] = e as u32 + 5; // out-of-bounds expert -> canonical NaN row
            for f32_out in [false, true] {
                if f32_out && dt == Dtype::F32 {
                    continue;
                }
                let run = |d: Device| {
                    let x = Array::from_slice(&xv, &[t, slots, k], d).unwrap().astype(dt);
                    let ix = Array::from_indices(&idx, &[t, slots], d).unwrap();
                    let w = Array::from_slice(&wv, &[e, n, k], d).unwrap().astype(dt);
                    let y = if f32_out { x.try_gather_seg_matmul_f32(&ix, &w).unwrap() } else { x.try_gather_seg_matmul(&ix, &w).unwrap() };
                    y.to_bits().unwrap()
                };
                let (gpu, cpu) = (run(Device::Gpu), run(Device::Cpu));
                assert_eq!(gpu, cpu, "{dt:?} t={t} f32_out={f32_out}");
                let nan = (if f32_out { Dtype::F32 } else { dt }).canonical_nan().unwrap();
                assert!(gpu[n..2 * n].iter().all(|&b| b == nan), "OOB expert row must be canonical NaN");
            }
        }
    }
}

fn tiny_model(moe: bool, dev: Device) -> LlamaModel {
    let mut r = Rng::new(0x5e60_0004);
    let (d, h, hkv, hd, ffn_inter, vocab) = (32, 2, 2, 16, 300, 48);
    let dt = Dtype::BF16;
    let mut ws = std::collections::HashMap::new();
    let mut add = |name: &str, shape: &[usize], scale: f32, bias: f32| {
        let n = shape.iter().product();
        let v: Vec<f32> = rand_vec(&mut r, n, scale).into_iter().map(|x| x + bias).collect();
        ws.insert(name.to_string(), Array::from_slice(&v, shape, dev).unwrap().astype(dt));
    };
    add("model.embed_tokens.weight", &[vocab, d], 0.5, 0.0);
    add("model.norm.weight", &[d], 0.2, 1.0);
    add("model.layers.0.input_layernorm.weight", &[d], 0.2, 1.0);
    add("model.layers.0.post_attention_layernorm.weight", &[d], 0.2, 1.0);
    add("model.layers.0.self_attn.q_proj.weight", &[h * hd, d], 0.5, 0.0);
    add("model.layers.0.self_attn.k_proj.weight", &[hkv * hd, d], 0.5, 0.0);
    add("model.layers.0.self_attn.v_proj.weight", &[hkv * hd, d], 0.5, 0.0);
    add("model.layers.0.self_attn.o_proj.weight", &[d, h * hd], 0.5, 0.0);
    if moe {
        let e = 3;
        add("model.layers.0.mlp.gate.weight", &[e, d], 0.5, 0.0);
        add("model.layers.0.mlp.switch_mlp.gate_proj.weight", &[e, ffn_inter, d], 0.5, 0.0);
        add("model.layers.0.mlp.switch_mlp.up_proj.weight", &[e, ffn_inter, d], 0.5, 0.0);
        add("model.layers.0.mlp.switch_mlp.down_proj.weight", &[e, d, ffn_inter], 0.5, 0.0);
    } else {
        add("model.layers.0.mlp.gate_proj.weight", &[ffn_inter, d], 0.5, 0.0);
        add("model.layers.0.mlp.up_proj.weight", &[ffn_inter, d], 0.5, 0.0);
        add("model.layers.0.mlp.down_proj.weight", &[d, ffn_inter], 0.5, 0.0);
    }
    let cfg = Config {
        hidden_size: d,
        num_layers: 1,
        num_heads: h,
        num_kv_heads: hkv,
        head_dim: hd,
        intermediate_size: ffn_inter,
        vocab_size: vocab,
        rms_norm_eps: 1e-5,
        rope_theta: 10000.0,
        rope_scaling: Default::default(),
        tie_word_embeddings: Some(true),
        quantization: None,
        moe: moe.then_some(MoeConfig {
            num_experts: 3,
            num_experts_per_tok: 2,
            moe_intermediate_size: ffn_inter,
            shared_intermediate_size: None,
            norm_topk_prob: true,
            decoder_sparse_step: 1,
            mlp_only_layers: vec![],
            sigmoid_pre_input: false,
            v3_routing: Default::default(),
        }),
        hybrid: None,
        language_model_prefix: false,
        layer_attn: None,
        attn_temp_scale: None,
        sliding_window: None,
    };
    LlamaModel::from_weights(cfg, &Weights::from_arrays(ws), dev).unwrap()
}

#[test]
fn model_split_k_gpu_equals_cpu_and_training_fails_closed() {
    assert_eq!("exact".parse::<MatmulImpl>().unwrap(), MatmulImpl::Exact);
    assert_eq!("split-k".parse::<MatmulImpl>().unwrap(), MatmulImpl::SplitK);
    assert_eq!("split_k".parse::<MatmulImpl>().unwrap(), MatmulImpl::SplitK);
    assert!("bogus".parse::<MatmulImpl>().is_err());

    for moe in [false, true] {
        let (mut g, mut c) = (tiny_model(moe, Device::Gpu), tiny_model(moe, Device::Cpu));
        g.matmul_impl = MatmulImpl::SplitK;
        c.matmul_impl = MatmulImpl::SplitK;
        let prompt = [1u32, 5, 9, 13, 17];
        let (mut cg, mut cc) = (g.new_cache(), c.new_cache());
        let pre_g = g.forward(&prompt, &mut cg, false).unwrap().to_bits().unwrap();
        let pre_c = c.forward(&prompt, &mut cc, false).unwrap().to_bits().unwrap();
        assert_eq!(pre_g, pre_c, "prefill GPU == CPU (moe={moe})");
        let dec_g = g.forward(&[21], &mut cg, true).unwrap().to_bits().unwrap();
        let dec_c = c.forward(&[21], &mut cc, true).unwrap().to_bits().unwrap();
        assert_eq!(dec_g, dec_c, "decode GPU == CPU (moe={moe})");
        // Cached prefill+decode == single-call prefill
        let mut c_full = g.new_cache();
        let full_last = g.forward(&[1, 5, 9, 13, 17, 21], &mut c_full, true).unwrap().to_bits().unwrap();
        assert_eq!(dec_g, full_last, "cached decode == full prefill (moe={moe})");
    }

    // Autodiff & training fail closed under SplitK
    let a = Array::from_slice(&[1.0f32; 8], &[2, 4], Device::Gpu).unwrap();
    let b = Array::from_slice(&[1.0f32; 8], &[4, 2], Device::Gpu).unwrap();
    let err = value_and_grad(|xs| xs[0].try_seg_matmul(&xs[1])?.try_reshape(&[4])?.try_sum(0), &[a, b]).unwrap_err();
    assert!(matches!(err, rustmlx::Error::Unsupported(_)), "expected Unsupported, got {err:?}");

    let mut m = tiny_model(false, Device::Gpu);
    m.matmul_impl = MatmulImpl::SplitK;
    assert!(matches!(FullTrainer::new(&m, FullTrainConfig::default()), Err(rustmlx::Error::Unsupported(_))));
    let ad = LoraAdapter::new(&m, LoraConfig::all_linear()).unwrap();
    m.adapter = Some(ad);
    assert!(matches!(LoraTrainer::new(&m, 1e-4, 0.0), Err(rustmlx::Error::Unsupported(_))));
}
