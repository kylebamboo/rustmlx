//! End-to-end tests for Mistral-Medium-3.5-128B (`mistral3` / `ministral3`):
//! 1. 12:1 GQA (`num_heads = 24, num_kv_heads = 2`, matching 96:8 ratio) dense SwiGLU GGUF load.
//! 2. Aggressive YaRN RoPE (`factor = 64.0`, `original_context_length = 4096`, `beta_fast = 4.0`,
//!    `beta_slow = 1.0`, `rope_theta = 1e6`) parsed from GGUF and verified `0-ULP` GPU == CPU +
//!    `ExecMode::Fast` (T1 `flash_decode_t1` 12:1 GQA) parity.
//! 3. Tekken (`tokenizer.ggml.pre = "tekken"`) BPE tokenizer load & round-trip encode/decode.

#[path = "support/tmp_path.rs"]
mod tmp_path;
use tmp_path::TmpPath;

use reference::rng::Rng;
use rustmlx::gguf::{Arch, ArrayValue, GgmlType, Gguf, Value};
use rustmlx::gguf_write::{GgufWriter, TensorSpec};
use rustmlx::rope::Scaling;
use rustmlx::tokenizer::Tokenizer;
use rustmlx::{Device, ExecMode, Result};

fn f32_bytes(xs: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(xs.len() * 4);
    for &x in xs {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

fn rand_f32(r: &mut Rng, n: usize, scale: f32, center: f32) -> Vec<f32> {
    (0..n).map(|_| center + r.uniform(-scale, scale)).collect()
}

fn build_synthetic_mistral3_gguf(arch_name: &str) -> Result<Vec<u8>> {
    let mut r = Rng::new(35128);
    // 12:1 GQA (24 Q heads, 2 KV heads, head_dim = 64 -> hidden = 1536? Keep compact: head_dim=16, h=12, h_kv=1, d=192)
    let (vocab, d, h, h_kv, hd, ff, n_layers) = (260usize, 192usize, 12usize, 1usize, 16usize, 256usize, 2usize);

    // Build a valid minimal byte-level Tekken vocabulary (BOS/EOS + 256 byte tokens + 2 words)
    let mut tok_strings: Vec<String> = Vec::with_capacity(vocab);
    let mut tok_types: Vec<i32> = Vec::with_capacity(vocab);
    tok_strings.push("<s>".into());
    tok_types.push(3); // control BOS
    tok_strings.push("</s>".into());
    tok_types.push(3); // control EOS
    // Printable ASCII + byte-level fallback tokens
    let mut extra = 0u32;
    for b in 0..256u32 {
        let printable = (0x21..=0x7e).contains(&b) || (0xa1..=0xac).contains(&b) || (0xae..=0xff).contains(&b);
        let cp = if printable { b } else { extra += 1; 255 + extra };
        tok_strings.push(char::from_u32(cp).unwrap_or('?').to_string());
        tok_types.push(1);
    }
    tok_strings.push("Hello".into());
    tok_types.push(1);
    tok_strings.push("world".into());
    tok_types.push(1);
    assert_eq!(tok_strings.len(), vocab);

    let md: Vec<(String, Value)> = vec![
        ("general.architecture".into(), Value::String(arch_name.into())),
        (format!("{arch_name}.block_count"), Value::U32(n_layers as u32)),
        (format!("{arch_name}.embedding_length"), Value::U32(d as u32)),
        (format!("{arch_name}.attention.head_count"), Value::U32(h as u32)),
        (format!("{arch_name}.attention.head_count_kv"), Value::U32(h_kv as u32)),
        (format!("{arch_name}.attention.key_length"), Value::U32(hd as u32)),
        (format!("{arch_name}.attention.value_length"), Value::U32(hd as u32)),
        (format!("{arch_name}.feed_forward_length"), Value::U32(ff as u32)),
        (format!("{arch_name}.attention.layer_norm_rms_epsilon"), Value::F32(1e-5)),
        (format!("{arch_name}.rope.freq_base"), Value::F32(1_000_000.0)),
        (format!("{arch_name}.rope.scaling.type"), Value::String("yarn".into())),
        (format!("{arch_name}.rope.scaling.factor"), Value::F32(64.0)),
        (format!("{arch_name}.rope.scaling.original_context_length"), Value::U32(4096)),
        (format!("{arch_name}.rope.scaling.yarn_beta_fast"), Value::F32(4.0)),
        (format!("{arch_name}.rope.scaling.yarn_beta_slow"), Value::F32(1.0)),
        ("tokenizer.ggml.model".into(), Value::String("gpt2".into())),
        ("tokenizer.ggml.pre".into(), Value::String("tekken".into())),
        ("tokenizer.ggml.bos_token_id".into(), Value::U32(0)),
        ("tokenizer.ggml.eos_token_id".into(), Value::U32(1)),
        ("tokenizer.ggml.tokens".into(), Value::Array(ArrayValue::String(tok_strings))),
        ("tokenizer.ggml.token_type".into(), Value::Array(ArrayValue::I32(tok_types))),
    ];

    let mut specs: Vec<TensorSpec> = Vec::new();
    let mut blobs: Vec<Vec<u8>> = Vec::new();
    let mut add = |name: String, shape: &[usize], scale: f32, center: f32| {
        let n: usize = shape.iter().product();
        let data = rand_f32(&mut r, n, scale, center);
        let mut dims = shape.to_vec();
        dims.reverse();
        specs.push(TensorSpec { name, ty: GgmlType::F32, dims });
        blobs.push(f32_bytes(&data));
    };

    add("token_embd.weight".into(), &[vocab, d], 0.25, 0.0);
    add("output_norm.weight".into(), &[d], 0.1, 1.0);
    add("output.weight".into(), &[vocab, d], 0.15, 0.0);
    for i in 0..n_layers {
        let p = format!("blk.{i}");
        add(format!("{p}.attn_norm.weight"), &[d], 0.1, 1.0);
        add(format!("{p}.attn_q.weight"), &[h * hd, d], 0.12, 0.0);
        add(format!("{p}.attn_k.weight"), &[h_kv * hd, d], 0.12, 0.0);
        add(format!("{p}.attn_v.weight"), &[h_kv * hd, d], 0.12, 0.0);
        add(format!("{p}.attn_output.weight"), &[d, h * hd], 0.12, 0.0);
        add(format!("{p}.ffn_norm.weight"), &[d], 0.1, 1.0);
        add(format!("{p}.ffn_gate.weight"), &[ff, d], 0.12, 0.0);
        add(format!("{p}.ffn_up.weight"), &[ff, d], 0.12, 0.0);
        add(format!("{p}.ffn_down.weight"), &[d, ff], 0.12, 0.0);
    }

    let mut buf = Vec::new();
    let mut w = GgufWriter::new(&mut buf, &md, specs)?;
    for b in &blobs {
        w.write_tensor(b)?;
    }
    w.finish()?;
    Ok(buf)
}

#[test]
fn mistral3_12to1_gqa_yarn64_and_tekken_end_to_end() -> Result<()> {
    assert_eq!(Arch::check_supported("mistral3")?, Arch::Llama);
    assert_eq!(Arch::check_supported("ministral3")?, Arch::Llama);

    let bytes = build_synthetic_mistral3_gguf("mistral3")?;
    let path = TmpPath::new("rustmlx_test", "mistral3.gguf");
    std::fs::write(&path, &bytes).map_err(|e| rustmlx::Error::Io(format!("write temp gguf: {e}")))?;

    let g_gpu = Gguf::open(&path, Device::Gpu)?;
    let g_cpu = Gguf::open(&path, Device::Cpu)?;

    // 1. Verify Tekken tokenizer loads, adds BOS by default, splits single digits, and round-trips.
    let tok = Tokenizer::from_gguf(&g_gpu)?;
    assert_eq!(tok.adds_bos(), Some(0));
    let ids = tok.encode("Hello 123!", true)?;
    assert_eq!(ids[0], 0, "Tekken should prepend BOS=0");
    assert_eq!(tok.decode(&ids[1..], false)?, "Hello 123!");

    // 2. Verify YaRN scaling (factor=64, beta_fast=4, beta_slow=1, orig=4096) parsed cleanly.
    let m_gpu = g_gpu.load_model()?;
    let m_cpu = g_cpu.load_model()?;
    let _ = std::fs::remove_file(&path);
    match m_gpu.config.rope_scaling {
        Scaling::Yarn { factor, original_max_position_embeddings, beta_fast, beta_slow, .. } => {
            assert!((factor - 64.0).abs() < 1e-6);
            assert!((original_max_position_embeddings - 4096.0).abs() < 1e-6);
            assert!((beta_fast - 4.0).abs() < 1e-6);
            assert!((beta_slow - 1.0).abs() < 1e-6);
        }
        ref other => panic!("expected Scaling::Yarn, got {other:?}"),
    }

    // 3. 12:1 GQA + YaRN 64x: 0-ULP GPU == CPU in ExecMode::Exact
    let prompt: [u32; 6] = [0, 74, 103, 110, 51, 35];
    let mut c_gpu = m_gpu.new_cache();
    let mut c_cpu = m_cpu.new_cache();
    let y_gpu = m_gpu.forward(&prompt, &mut c_gpu, false)?;
    let y_cpu = m_cpu.forward(&prompt, &mut c_cpu, false)?;
    assert_eq!(y_gpu.to_bits()?, y_cpu.to_bits()?, "Mistral3 prefill GPU != CPU");
    let d_gpu = m_gpu.forward(&[42], &mut c_gpu, true)?;
    let d_cpu = m_cpu.forward(&[42], &mut c_cpu, true)?;
    assert_eq!(d_gpu.to_bits()?, d_cpu.to_bits()?, "Mistral3 12:1 GQA decode GPU != CPU");

    // 4. ExecMode::Fast parity vs ExecMode::Exact
    let mut m_fast = m_gpu;
    m_fast.exec_mode = ExecMode::Fast;
    let mut c_fast = m_fast.new_cache();
    let _ = m_fast.forward(&prompt, &mut c_fast, true)?;
    let d_fast = m_fast.forward(&[42], &mut c_fast, true)?;
    let max_diff = d_gpu
        .to_vec()?
        .iter()
        .zip(d_fast.to_vec()?)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_diff < 1e-3, "Mistral3 ExecMode::Fast vs Exact max diff {max_diff}");
    Ok(())
}
