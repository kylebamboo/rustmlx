#![allow(clippy::unwrap_used, clippy::expect_used)]
//! Llama 4 (`general.architecture = "llama4"`, Scout / Maverick) integration tests
//! (docs/FP_CONTRACT_LLAMA4.md):
//! 1. `"llama4"` (`PRE_TYPE_GPT4O`) GGUF pre-tokenizer & `<|eot|>` control promotion,
//! 2. 2-shard split `llama4` GGUF (`IQ4_XS` / `Q5_K` / `Q6_K` / `Q4_K` / `F32`) with `rope_freqs.weight`,
//!    iRoPE (`3` interleaved-RoPE + post-RoPE Q/K RMSNorm + `1` NoPE with temperature scaling),
//!    disjoint chunked local attention, sigmoid pre-input MoE routing, and ungated shared expert,
//! 3. `GPU == CPU` bit-exact inference, cached decode == prefill, and `attn+experts` `IQ4_XS` QLoRA.

#[path = "support/tmp_path.rs"]
mod tmp_path;
use tmp_path::TmpPath;

use rustmlx::gguf::{Arch, ArrayValue, GgmlType, Gguf, Value};
use rustmlx::gguf_write::{GgufWriter, TensorSpec};
use rustmlx::kvcache::KvCacheConfig;
use rustmlx::llama4::nope_temp_scale;
use rustmlx::lora::{Batch, LoraAdapter, LoraConfig, LoraTrainer, completion_mask};
use rustmlx::tokenizer::Tokenizer;
use rustmlx::{Array, Device, Dtype};
use std::path::{Path, PathBuf};

struct Rng(u64);
impl Rng {
    fn next_f32(&mut self, scale: f32) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u = ((self.0 >> 40) as f32) / ((1u64 << 24) as f32);
        (2.0 * u - 1.0) * scale
    }
    fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| self.next_f32(scale)).collect()
    }
}

fn bits(a: &Array) -> Vec<u32> {
    a.to_bits().unwrap()
}

struct GTensor {
    name: String,
    ty: GgmlType,
    dims: Vec<usize>,
    data: Vec<u8>,
}

/// Build raw `IQ4_XS` super-blocks (136 bytes per 256 weights: `f16 d`, `u16 scales_h`,
/// `scales_l[4]`, `qs[128]`) so `IQ4_XS` forward and transposed-VJP kernels are exercised directly.
fn encode_iq4_xs_blocks(v: &[f32]) -> Vec<u8> {
    assert_eq!(v.len() % 256, 0);
    let mut out = Vec::with_capacity((v.len() / 256) * 136);
    for blk in v.as_chunks::<256>().0 {
        let d_f16 = reference::dtype::Dtype::F16.store(0.01) as u16;
        out.extend_from_slice(&d_f16.to_le_bytes());
        // ls = 33 (ls - 32 = 1) for all 8 sub-blocks of 32: low 4 bits = 1, high 2 bits = 2 (0b10_0001 = 33)
        let scales_h: u16 = 0b10_10_10_10_10_10_10_10;
        out.extend_from_slice(&scales_h.to_le_bytes());
        out.extend_from_slice(&[0x11, 0x11, 0x11, 0x11]);
        for sub in blk.as_chunks::<32>().0 {
            for j in 0..16 {
                let q = |x: f32| -> u8 { ((x * 20.0 + 8.0).round().clamp(0.0, 15.0)) as u8 };
                out.push(q(sub[j]) | (q(sub[j + 16]) << 4));
            }
        }
    }
    out
}

fn gt(name: &str, v: &[f32], shape: &[usize], ty: GgmlType) -> GTensor {
    let data = match ty {
        GgmlType::F32 => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
        GgmlType::IQ4_XS => encode_iq4_xs_blocks(v),
        t => rustmlx::gguf_quantize::encode(t, v, *shape.last().unwrap(), 1, None).unwrap(),
    };
    GTensor { name: name.into(), ty, dims: shape.iter().rev().copied().collect(), data }
}

fn write_gguf_at(path: &Path, md: &[(String, Value)], ts: &[GTensor]) {
    let specs = ts.iter().map(|t| TensorSpec { name: t.name.clone(), ty: t.ty, dims: t.dims.clone() }).collect();
    let f = std::io::BufWriter::new(std::fs::File::create(path).unwrap());
    let mut w = GgufWriter::new(f, md, specs).unwrap();
    for t in ts {
        w.write_tensor(&t.data).unwrap();
    }
    w.finish().unwrap();
}

#[test]
fn llama4_gpt4o_gguf_pretokenizer_splits_camelcase_unicode_and_urls() {
    let g2 = Gguf::open(
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/gguf_tok_qwen35.gguf"),
        Device::Cpu,
    )
    .unwrap();
    let mut hdr = g2.header().clone();
    for (k, v) in &mut hdr.metadata {
        if k == "tokenizer.ggml.pre" {
            *v = Value::String("llama4".into());
        }
    }
    let tok = Tokenizer::from_gguf_header(&hdr).unwrap();
    assert_eq!(
        tok.pre_tokenize("fooBar HTTPServer's éA 12345 /a/b/\ncafe\u{0301} /\n//bar"),
        vec![
            "foo",
            "Bar",
            "ĠHTTPServer's",
            "ĠÃ©",
            "A",
            "Ġ",
            "123",
            "45",
            "Ġ/",
            "a",
            "/b",
            "/Ċ",
            "cafeÌģ",
            "Ġ/Ċ//",
            "bar",
        ]
    );
}

#[test]
fn llama4_scout_split_gguf_irope_sigmoid_moe_and_iq4xs_qlora_gpu_eq_cpu() {
    // Dimensions divisible by 256 so IQ4_XS, Q4_K, Q5_K, and Q6_K super-blocks all apply!
    let (d, v, layers) = (256usize, 64usize, 4usize);
    let (h, hkv, hd) = (4usize, 2usize, 64usize);
    let (ne, top_e, exp_ff) = (8usize, 1usize, 256usize);
    // Use sliding_window = 4 so chunked local attention (chunk 0 = [0..4), chunk 1 = [4..8))
    // AND NoPE layer 3 full-context attention both fire on an 11-token sequence!
    let swa = 4usize;

    let mut rng = Rng(0x4c4c_414d_4134);
    let norm_vec = |r: &mut Rng, n: usize| -> Vec<f32> { r.vec(n, 0.2).into_iter().map(|x| 1.0 + x).collect() };
    let rope_freqs: Vec<f32> = (0..hd / 2).map(|j| if j < hd / 4 { 1.0 } else { 4.0 }).collect();

    let mut s1_ts = vec![
        gt("token_embd.weight", &rng.vec(v * d, 0.5), &[v, d], GgmlType::Q4_K),
        gt("output_norm.weight", &norm_vec(&mut rng, d), &[d], GgmlType::F32),
        gt("output.weight", &rng.vec(v * d, 0.4), &[v, d], GgmlType::Q6_K),
        gt("rope_freqs.weight", &rope_freqs, &[hd / 2], GgmlType::F32),
    ];
    let mut s2_ts = Vec::new();

    for i in 0..layers {
        let dst = if i < 2 { &mut s1_ts } else { &mut s2_ts };
        dst.push(gt(&format!("blk.{i}.attn_norm.weight"), &norm_vec(&mut rng, d), &[d], GgmlType::F32));
        dst.push(gt(&format!("blk.{i}.attn_q.weight"), &rng.vec(h * hd * d, 0.25), &[h * hd, d], GgmlType::IQ4_XS));
        dst.push(gt(&format!("blk.{i}.attn_k.weight"), &rng.vec(hkv * hd * d, 0.25), &[hkv * hd, d], GgmlType::IQ4_XS));
        dst.push(gt(&format!("blk.{i}.attn_v.weight"), &rng.vec(hkv * hd * d, 0.25), &[hkv * hd, d], GgmlType::Q4_K));
        dst.push(gt(&format!("blk.{i}.attn_output.weight"), &rng.vec(d * h * hd, 0.25), &[d, h * hd], GgmlType::IQ4_XS));
        dst.push(gt(&format!("blk.{i}.ffn_norm.weight"), &norm_vec(&mut rng, d), &[d], GgmlType::F32));
        dst.push(gt(&format!("blk.{i}.ffn_gate_inp.weight"), &rng.vec(ne * d, 0.3), &[ne, d], GgmlType::F32));
        dst.push(gt(&format!("blk.{i}.ffn_gate_exps.weight"), &rng.vec(ne * exp_ff * d, 0.25), &[ne, exp_ff, d], GgmlType::IQ4_XS));
        dst.push(gt(&format!("blk.{i}.ffn_up_exps.weight"), &rng.vec(ne * exp_ff * d, 0.25), &[ne, exp_ff, d], GgmlType::IQ4_XS));
        dst.push(gt(&format!("blk.{i}.ffn_down_exps.weight"), &rng.vec(ne * d * exp_ff, 0.25), &[ne, d, exp_ff], GgmlType::IQ4_XS));
        dst.push(gt(&format!("blk.{i}.ffn_gate_shexp.weight"), &rng.vec(exp_ff * d, 0.25), &[exp_ff, d], GgmlType::IQ4_XS));
        dst.push(gt(&format!("blk.{i}.ffn_up_shexp.weight"), &rng.vec(exp_ff * d, 0.25), &[exp_ff, d], GgmlType::IQ4_XS));
        dst.push(gt(&format!("blk.{i}.ffn_down_shexp.weight"), &rng.vec(d * exp_ff, 0.25), &[d, exp_ff], GgmlType::IQ4_XS));
    }

    let total = s1_ts.len() + s2_ts.len();
    let u = |x: usize| Value::U32(x as u32);
    let md1 = vec![
        ("general.architecture".into(), Value::String("llama4".into())),
        ("split.no".into(), u(0)),
        ("split.count".into(), u(2)),
        ("split.tensors.count".into(), u(total)),
        ("llama4.block_count".into(), u(layers)),
        ("llama4.embedding_length".into(), u(d)),
        ("llama4.vocab_size".into(), u(v)),
        ("llama4.attention.head_count".into(), u(h)),
        ("llama4.attention.head_count_kv".into(), u(hkv)),
        ("llama4.attention.key_length".into(), u(hd)),
        ("llama4.attention.value_length".into(), u(hd)),
        ("llama4.attention.layer_norm_rms_epsilon".into(), Value::F32(1e-5)),
        ("llama4.attention.sliding_window".into(), u(swa)),
        ("llama4.attention.temperature_floor_scale".into(), u(4)),
        ("llama4.attention.temperature_scale".into(), Value::F32(0.1)),
        ("llama4.rope.dimension_count".into(), u(hd)),
        ("llama4.rope.freq_base".into(), Value::F32(500_000.0)),
        ("llama4.expert_count".into(), u(ne)),
        ("llama4.expert_used_count".into(), u(top_e)),
        ("llama4.expert_feed_forward_length".into(), u(exp_ff)),
        ("llama4.feed_forward_length".into(), u(exp_ff * 2)),
        ("llama4.interleave_moe_layer_step".into(), u(1)),
        ("tokenizer.ggml.model".into(), Value::String("gpt2".into())),
        ("tokenizer.ggml.pre".into(), Value::String("llama4".into())),
        ("tokenizer.ggml.tokens".into(), Value::Array(ArrayValue::String((0..v).map(|i| format!("t{i}")).collect()))),
        ("tokenizer.ggml.token_type".into(), Value::Array(ArrayValue::I32(vec![1; v]))),
        ("tokenizer.ggml.merges".into(), Value::Array(ArrayValue::String(vec![]))),
    ];
    let md2 = vec![
        ("split.no".into(), u(1)),
        ("split.count".into(), u(2)),
        ("split.tensors.count".into(), u(total)),
    ];

    let dir = TmpPath::dir("rustmlx-llama4", "e2e");
    let p1: PathBuf = dir.join("l4-00001-of-00002.gguf");
    let p2: PathBuf = dir.join("l4-00002-of-00002.gguf");
    write_gguf_at(&p1, &md1, &s1_ts);
    write_gguf_at(&p2, &md2, &s2_ts);

    let g_gpu = Gguf::open(&p1, Device::Gpu).unwrap();
    let g_cpu = Gguf::open(&p1, Device::Cpu).unwrap();
    assert_eq!(g_gpu.model_config().unwrap().arch, Arch::Llama4);
    let mut m_gpu = g_gpu.load_model().unwrap();
    let mut m_cpu = g_cpu.load_model().unwrap();
    drop((g_gpu, g_cpu));

    // Verify temperature scale formula 0-ULP (< floor - 1 -> 1.0; >= floor - 1 -> 1 + s * log_f32(bucket))
    assert_eq!(nope_temp_scale(0, 8192, 0.1).to_bits(), 1.0f32.to_bits());
    assert_eq!(nope_temp_scale(8190, 8192, 0.1).to_bits(), 1.0f32.to_bits());
    let want_t8191 = reference::ops::add(1.0, reference::ops::mul(0.1, reference::math::log_f32(2.0)));
    assert_eq!(nope_temp_scale(8191, 8192, 0.1).to_bits(), want_t8191.to_bits());

    // 11 tokens spans 3 disjoint iRoPE chunks ([0..4), [4..8), [8..11)) while NoPE layer 3 sees all!
    let seq = [1u32, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41];
    let prompt = &seq[..7];
    let decode = &seq[7..];

    // 1. Default bf16 KV cache: GPU == CPU bit-exact across chunk boundaries
    let mut cg_bf16 = m_gpu.new_cache();
    let mut cc_bf16 = m_cpu.new_cache();
    assert_eq!(bits(&m_gpu.forward(prompt, &mut cg_bf16, false).unwrap()), bits(&m_cpu.forward(prompt, &mut cc_bf16, false).unwrap()));
    for &tok in decode {
        assert_eq!(bits(&m_gpu.forward(&[tok], &mut cg_bf16, true).unwrap()), bits(&m_cpu.forward(&[tok], &mut cc_bf16, true).unwrap()));
    }

    // 2. f32 KV cache: cached prefill+decode == uncached hidden_states == CPU bit-for-bit!
    let uncached = bits(&m_gpu.logits_from_hidden(&m_gpu.hidden_states(&seq).unwrap()).unwrap());
    let uncached_cpu = bits(&m_cpu.logits_from_hidden(&m_cpu.hidden_states(&seq).unwrap()).unwrap());
    assert_eq!(uncached, uncached_cpu);
    let mut c_f32 = m_gpu.new_cache_with(KvCacheConfig { store_dtype: Some(Dtype::F32), ..Default::default() }).unwrap();
    let mut stepped = bits(&m_gpu.forward(prompt, &mut c_f32, false).unwrap());
    for &tok in decode {
        stepped.extend(bits(&m_gpu.forward(&[tok], &mut c_f32, true).unwrap()));
    }
    assert_eq!(stepped, uncached, "Llama 4 chunked iRoPE cached decode != uncached prefill");

    // 2b. Architectural mutation checks: disabling NoPE temperature scaling, QK-norm, chunking, or
    //     rope_freqs on `m_gpu` must change the output logits (proves every iRoPE branch is active!).
    {
        let mut l4_mut = (**m_gpu.llama4.as_ref().unwrap()).clone();
        l4_mut.config.attn_temp_scale = 0.0;
        let orig = m_gpu.llama4.replace(Box::new(l4_mut));
        let mut_temp = bits(&m_gpu.logits_from_hidden(&m_gpu.hidden_states(&seq).unwrap()).unwrap());
        m_gpu.llama4 = orig;
        assert_ne!(mut_temp, uncached, "NoPE temperature scaling (`temp_arr`) had no effect on logits!");

        let mut l4_mut = (**m_gpu.llama4.as_ref().unwrap()).clone();
        l4_mut.config.use_qk_norm = false;
        let orig = m_gpu.llama4.replace(Box::new(l4_mut));
        let mut_qkn = bits(&m_gpu.logits_from_hidden(&m_gpu.hidden_states(&seq).unwrap()).unwrap());
        m_gpu.llama4 = orig;
        assert_ne!(mut_qkn, uncached, "iRoPE QK-norm had no effect on logits!");

        let mut l4_mut = (**m_gpu.llama4.as_ref().unwrap()).clone();
        l4_mut.config.attn_chunk_size = 16;
        let orig = m_gpu.llama4.replace(Box::new(l4_mut));
        let mut_chk = bits(&m_gpu.logits_from_hidden(&m_gpu.hidden_states(&seq).unwrap()).unwrap());
        m_gpu.llama4 = orig;
        assert_ne!(mut_chk, uncached, "disjoint iRoPE chunk boundary had no effect on logits!");

        let mut l4_mut = (**m_gpu.llama4.as_ref().unwrap()).clone();
        l4_mut.rope_freqs = None;
        let orig = m_gpu.llama4.replace(Box::new(l4_mut));
        let mut_rf = bits(&m_gpu.logits_from_hidden(&m_gpu.hidden_states(&seq).unwrap()).unwrap());
        m_gpu.llama4 = orig;
        assert_ne!(mut_rf, uncached, "rope_freqs scaling had no effect on logits!");
    }

    // 3. IQ4_XS `attn+experts` QLoRA: B = 0 identity, loss drops, GPU == CPU == save/load bit-exact!
    let cfg = LoraConfig {
        r: 4,
        alpha: 8.0,
        target_modules: LoraConfig::parse_targets("attn+experts").unwrap(),
        seed: 7,
        ..LoraConfig::default()
    };
    m_gpu.adapter = Some(LoraAdapter::new(&m_gpu, cfg.clone()).unwrap());
    m_cpu.adapter = Some(LoraAdapter::new(&m_cpu, cfg).unwrap());
    assert_eq!(bits(&m_gpu.logits_from_hidden(&m_gpu.hidden_states(prompt).unwrap()).unwrap()), &uncached[..prompt.len() * v]);

    let batch = Batch::new(vec![(seq.to_vec(), completion_mask(4, seq.len()))], 0).unwrap();
    let mut tr_g = LoraTrainer::new(&m_gpu, 3e-3, 0.01).unwrap();
    let mut tr_c = LoraTrainer::new(&m_cpu, 3e-3, 0.01).unwrap();
    let mut losses = Vec::new();
    for step in 0..5 {
        let sg = tr_g.step_batch(&mut m_gpu, &batch).unwrap();
        let sc = tr_c.step_batch(&mut m_cpu, &batch).unwrap();
        assert_eq!(sg.loss.to_bits(), sc.loss.to_bits(), "step {step} loss GPU != CPU");
        assert_eq!(sg.grad_norm.to_bits(), sc.grad_norm.to_bits(), "step {step} grad_norm GPU != CPU");
        losses.push(sg.loss);
    }
    assert!(losses[4] < losses[0], "Llama 4 QLoRA loss did not drop: {losses:?}");
    let gp: Vec<Vec<u32>> = m_gpu.adapter.as_ref().unwrap().params().iter().map(bits).collect();
    let cp: Vec<Vec<u32>> = m_cpu.adapter.as_ref().unwrap().params().iter().map(bits).collect();
    assert_eq!(gp, cp);

    let ad_dir = dir.join("adapter");
    m_gpu.adapter.as_ref().unwrap().save(&ad_dir).unwrap();
    let after_logits = bits(&m_gpu.logits_from_hidden(&m_gpu.hidden_states(prompt).unwrap()).unwrap());
    m_gpu.adapter = Some(LoraAdapter::load(&ad_dir, &m_gpu).unwrap());
    assert_eq!(bits(&m_gpu.logits_from_hidden(&m_gpu.hidden_states(prompt).unwrap()).unwrap()), after_logits);

    // 4. Review regressions:
    // - forward_tapped & hidden_states_at match LlamaModel::forward bit-for-bit on Llama 4
    // - KvCache::for_model & AttnImpl::Flash fail-closed upfront on token 0 (not at token > swa)
    // - per-layer blk.{i}.rope_freqs.weight loads identically (and disagreeing blk.{i}.rope_freqs is refused)
    // - llama4.expert_gating_func = 1 (softmax) is refused
    m_gpu.adapter = None;
    let mut c_ref = m_gpu.new_cache();
    let mut c_tap = m_gpu.new_cache();
    let y_ref = m_gpu.forward(&seq, &mut c_ref, false).unwrap();
    let (y_tap, _) = m_gpu.forward_tapped(&seq, &mut c_tap, false, 1).unwrap();
    assert_eq!(bits(&y_ref), bits(&y_tap), "Llama 4 forward_tapped != forward (bf16 KV)");
    let mut c_tap_f32 = m_gpu.new_cache_with(KvCacheConfig { store_dtype: Some(Dtype::F32), ..Default::default() }).unwrap();
    let (y_tap_f32, tap1) = m_gpu.forward_tapped(&seq, &mut c_tap_f32, false, 1).unwrap();
    assert_eq!(bits(&y_tap_f32), uncached, "Llama 4 forward_tapped (f32 KV) != uncached");
    let hs1 = m_gpu.hidden_states_at(&seq, &[1]).unwrap();
    assert_eq!(bits(&tap1), bits(&hs1[0]), "Llama 4 hidden_states_at != forward_tapped residual (f32 KV)");

    assert!(matches!(m_gpu.new_cache_with(KvCacheConfig { window: Some(2), ..Default::default() }), Err(rustmlx::Error::Unsupported(_))));
    m_gpu.attn_impl = rustmlx::AttnImpl::Flash;
    let mut c_fl = m_gpu.new_cache();
    assert!(matches!(m_gpu.forward(&seq[..2], &mut c_fl, true), Err(rustmlx::Error::Unsupported(_))));
    m_gpu.attn_impl = rustmlx::AttnImpl::Exact;

    // Per-layer blk.0.rope_freqs.weight (without top-level rope_freqs.weight) loads and matches logits bit-for-bit
    let mut per_layer_ts: Vec<GTensor> = s1_ts
        .iter()
        .chain(&s2_ts)
        .map(|t| GTensor {
            name: if t.name == "rope_freqs.weight" { "blk.0.rope_freqs.weight".into() } else { t.name.clone() },
            ty: t.ty,
            dims: t.dims.clone(),
            data: t.data.clone(),
        })
        .collect();
    let single_md: Vec<(String, Value)> = md1.iter().filter(|(k, _)| !k.starts_with("split.")).cloned().collect();
    let pl_path = dir.join("l4_per_layer_rf.gguf");
    write_gguf_at(&pl_path, &single_md, &per_layer_ts);
    let m_pl = Gguf::open(&pl_path, Device::Gpu).unwrap().load_model().unwrap();
    assert_eq!(bits(&m_pl.logits_from_hidden(&m_pl.hidden_states(&seq).unwrap()).unwrap()), uncached);

    // Disagreeing blk.1.rope_freqs.weight is refused
    let bad_rf: Vec<f32> = (0..hd / 2).map(|_| 2.0).collect();
    per_layer_ts.push(gt("blk.1.rope_freqs.weight", &bad_rf, &[hd / 2], GgmlType::F32));
    let bad_rf_path = dir.join("l4_bad_rf.gguf");
    write_gguf_at(&bad_rf_path, &single_md, &per_layer_ts);
    assert!(matches!(Gguf::open(&bad_rf_path, Device::Cpu).unwrap().load_model(), Err(rustmlx::Error::Unsupported(_))));

    // llama4.expert_gating_func = 1 (softmax) is refused instead of silently overridden to sigmoid
    let mut bad_gate_md = single_md;
    bad_gate_md.retain(|(k, _)| k != "llama4.expert_gating_func");
    bad_gate_md.push(("llama4.expert_gating_func".into(), Value::U32(1)));
    let bad_gate_path = dir.join("l4_bad_gate.gguf");
    write_gguf_at(&bad_gate_path, &bad_gate_md, &per_layer_ts[..per_layer_ts.len() - 1]);
    assert!(matches!(Gguf::open(&bad_gate_path, Device::Cpu).unwrap().load_model(), Err(rustmlx::Error::Unsupported(_))));

    // 5. MoE routing probes (pre-MLP taps) run on Llama 4: on one-token prompts block 0's attention
    //    output is its value row, so the pre-MLP state post_attn_norm(x + o(v)) is computed here
    //    independently and routed with SparseMoe::route_tokens; the probe's mass delta must match
    //    bit for bit, and GPU == CPU.
    let route_one = |m: &rustmlx::nn::LlamaModel, tok: u32| -> (Vec<u32>, Vec<f32>) {
        let mm = m.effective_matmul();
        let layer = &m.layers[0];
        let rustmlx::nn::Mixer::Attention(a) = &layer.mixer else { panic!("attention mixer") };
        let x = m.embed.forward(&[tok], m.device).unwrap().try_reshape(&[1, 1, d]).unwrap();
        let qkv = a.qkv.forward_with(&layer.input_norm.forward(&x).unwrap(), mm).unwrap();
        let heads: Vec<Array> = (0..h).map(|j| qkv[2].try_slice(-1, (j / (h / hkv)) * hd, (j / (h / hkv) + 1) * hd).unwrap()).collect();
        let o = Array::try_concatenate(&heads.iter().collect::<Vec<_>>(), 2).unwrap();
        let x_mid = x.try_binary(&a.o.forward_with(&o, mm).unwrap(), rustmlx::BinaryOp::Add).unwrap();
        let hm = layer.post_attn_norm.forward(&x_mid).unwrap();
        let rustmlx::nn::FeedForward::Moe(moe) = &layer.mlp else { panic!("MoE layer") };
        let (idx, w) = moe.route_tokens(&hm).unwrap();
        (idx.to_bits().unwrap(), w.try_astype(Dtype::F32).unwrap().to_vec().unwrap())
    };
    let mass = |r: (Vec<u32>, Vec<f32>)| -> Vec<f64> {
        let mut acc = vec![0f64; ne];
        r.0.iter().zip(&r.1).for_each(|(&e, &w)| acc[e as usize] += f64::from(w));
        acc
    };
    m_cpu.adapter = None;
    let (ma, mb) = (mass(route_one(&m_gpu, 9)), mass(route_one(&m_gpu, 41)));
    let want: Vec<f64> = ma.iter().zip(&mb).map(|(a, b)| a - b).collect();
    let probe = |m: &rustmlx::nn::LlamaModel| rustmlx::abliterate::probe_moe_routing(m, &[vec![9]], &[vec![41]], &[0, 2], 1).unwrap();
    let (pg, pc) = (probe(&m_gpu), probe(&m_cpu));
    assert_eq!(pg, pc, "Llama 4 probe_moe_routing GPU != CPU");
    assert_eq!(pg[&0], want, "Llama 4 pre-MLP probe != independent post_attn_norm(x + o(v)) routing");
    assert!(want.iter().any(|&v| v != 0.0), "the two prompts route identically: the check is vacuous");

    // the `abliterate --mode excise` up-front check refuses Llama 4 (no bundle, no forward)
    m_gpu.adapter = None;
    let out = dir.join("excise-out");
    let cfg = rustmlx::abliterate::ExciseConfig::dense_default(m_gpu.layers.len());
    let e = rustmlx::abliterate::check_excise_export_supported(&m_gpu, &cfg, None, &out).unwrap_err().to_string();
    assert!(e.contains("Llama 4"), "{e}");

    std::fs::remove_dir_all(&dir).ok();
}
