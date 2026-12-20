//! Mistral Small 4 (`general.architecture = "mistral4"`): DeepSeek-style MLA with a fused
//! `ffn_gate_up_exps` tensor, softmax routing with a shared expert and no router bias, YaRN
//! `mscale` and the Llama-4 query temperature, through `Gguf::open` -> `load_model`.
//! Tier T2: GPU == CPU 0-ULP; the fused tensor is exactly the split gate/up pair (F32 and Q8_0);
//! the temperature is position dependent (chunked == one-shot) and defaults on when the key is
//! absent.

#[path = "support/tmp_path.rs"]
mod tmp_path;
use tmp_path::TmpPath;

use reference::rng::Rng;
use rustmlx::gguf::{GgmlType, Gguf, Value};
use rustmlx::gguf_write::{GgufWriter, TensorSpec};
use rustmlx::kvcache::KvCacheConfig;
use rustmlx::{Device, Result};

#[derive(Clone, Copy)]
struct Opts {
    fused: bool,
    q8_experts: bool,
    /// `None`: no `attention.temperature_scale` key; `Some(s)`: key `s` with length 4.
    temp: Option<f32>,
}

const D: usize = 64;
const H: usize = 4;
const DC: usize = 32;
const DN: usize = 16;
const DR: usize = 16;
const DV: usize = 16;
const E: usize = 8;
const IM: usize = 32;

fn f32_bytes(xs: &[f32]) -> Vec<u8> {
    xs.iter().flat_map(|x| x.to_le_bytes()).collect()
}

struct Builder {
    r: Rng,
    specs: Vec<TensorSpec>,
    blobs: Vec<Vec<u8>>,
}

impl Builder {
    fn rand(&mut self, n: usize, scale: f32, center: f32) -> Vec<f32> {
        (0..n).map(|_| center + self.r.uniform(-scale, scale)).collect()
    }

    /// `shape` is row-major (outermost first); GGUF `dims` is innermost first.
    fn put(&mut self, name: String, shape: &[usize], data: Vec<f32>, q8: bool) {
        let mut dims = shape.to_vec();
        dims.reverse();
        if q8 {
            let row = shape[shape.len() - 1];
            let bytes: Vec<u8> = data.chunks(row).flat_map(|c| reference::gguf_quant::quantize_q8_0(c, None).unwrap_or_default()).collect();
            self.specs.push(TensorSpec { name, ty: GgmlType::Q8_0, dims });
            self.blobs.push(bytes);
        } else {
            self.specs.push(TensorSpec { name, ty: GgmlType::F32, dims });
            self.blobs.push(f32_bytes(&data));
        }
    }

    fn add(&mut self, name: String, shape: &[usize], scale: f32, center: f32, q8: bool) {
        let data = self.rand(shape.iter().product(), scale, center);
        self.put(name, shape, data, q8);
    }
}

fn build(o: Opts) -> Result<Vec<u8>> {
    build_scaled(o, Scales::default())
}

/// Weight scales of the feed-forward parts (`gate_up` / `down`: the routed experts; `shared_*`: the
/// shared expert; `dense`: a dense leading layer 0 with that gate/up scale and `dense_down`, if set).
#[derive(Clone, Copy)]
struct Scales {
    gate_up: f32,
    down: f32,
    shared_gate_up: f32,
    shared_down: f32,
    dense: Option<(f32, f32)>,
    /// `general.architecture` and the key prefix.
    arch: &'static str,
    /// Metadata keys (without the arch prefix) to leave out.
    drop_keys: &'static [&'static str],
    /// `rope.scaling.yarn_log_multiplier` (0.1 x `mscale_all_dim`) and `rope.scaling.attn_factor`, if set.
    log_mul: f32,
    attn_factor: Option<f32>,
}

impl Default for Scales {
    fn default() -> Self {
        Scales { gate_up: 0.2, down: 0.2, shared_gate_up: 0.2, shared_down: 0.2, dense: None, arch: "mistral4", drop_keys: &[], log_mul: 0.1, attn_factor: None }
    }
}

/// `gate_up` / `down`: uniform scale of the routed experts' weights.
fn build_scaled(o: Opts, sc: Scales) -> Result<Vec<u8>> {
    let (gate_up, down) = (sc.gate_up, sc.down);
    let r = Rng::new(4242);
    let (vocab, q_rank, layers) = (64usize, 32usize, 2usize);
    let a = sc.arch;
    let mut md: Vec<(String, Value)> = vec![
        ("general.architecture".into(), Value::String(a.into())),
        (format!("{a}.block_count"), Value::U32(layers as u32)),
        (format!("{a}.context_length"), Value::U32(65536)),
        (format!("{a}.embedding_length"), Value::U32(D as u32)),
        (format!("{a}.feed_forward_length"), Value::U32(96)),
        (format!("{a}.attention.head_count"), Value::U32(H as u32)),
        (format!("{a}.attention.head_count_kv"), Value::U32(1)),
        (format!("{a}.attention.key_length"), Value::U32((DC + DR) as u32)),
        (format!("{a}.attention.value_length"), Value::U32(DC as u32)),
        (format!("{a}.attention.key_length_mla"), Value::U32((DN + DR) as u32)),
        (format!("{a}.attention.value_length_mla"), Value::U32(DV as u32)),
        (format!("{a}.attention.q_lora_rank"), Value::U32(q_rank as u32)),
        (format!("{a}.attention.kv_lora_rank"), Value::U32(DC as u32)),
        (format!("{a}.attention.layer_norm_rms_epsilon"), Value::F32(1e-6)),
        (format!("{a}.rope.dimension_count"), Value::U32(DR as u32)),
        (format!("{a}.rope.freq_base"), Value::F32(10000.0)),
        (format!("{a}.rope.scaling.type"), Value::String("yarn".into())),
        (format!("{a}.rope.scaling.factor"), Value::F32(128.0)),
        (format!("{a}.rope.scaling.original_context_length"), Value::U32(8192)),
        (format!("{a}.rope.scaling.yarn_beta_fast"), Value::F32(32.0)),
        (format!("{a}.rope.scaling.yarn_beta_slow"), Value::F32(1.0)),
        (format!("{a}.rope.scaling.yarn_log_multiplier"), Value::F32(sc.log_mul)),
        (format!("{a}.leading_dense_block_count"), Value::U32(u32::from(sc.dense.is_some()))),
        (format!("{a}.expert_count"), Value::U32(E as u32)),
        (format!("{a}.expert_used_count"), Value::U32(2)),
        (format!("{a}.expert_feed_forward_length"), Value::U32(IM as u32)),
        (format!("{a}.expert_shared_count"), Value::U32(1)),
        (format!("{a}.expert_group_count"), Value::U32(1)),
        (format!("{a}.expert_group_used_count"), Value::U32(1)),
        (format!("{a}.expert_weights_scale"), Value::F32(1.0)),
        (format!("{a}.expert_weights_norm"), Value::Bool(true)),
    ];
    if let Some(s) = o.temp {
        md.push((format!("{a}.attention.temperature_scale"), Value::F32(s)));
        md.push((format!("{a}.attention.temperature_length"), Value::U32(4)));
    }
    if let Some(af) = sc.attn_factor {
        md.push((format!("{a}.rope.scaling.attn_factor"), Value::F32(af)));
    }
    md.retain(|(k, _)| !sc.drop_keys.iter().any(|d| *k == format!("{a}.{d}")));
    let mut bd = Builder { r, specs: Vec::new(), blobs: Vec::new() };
    bd.add("token_embd.weight".into(), &[vocab, D], 0.5, 0.0, false);
    bd.add("output_norm.weight".into(), &[D], 0.2, 1.0, false);
    bd.add("output.weight".into(), &[vocab, D], 1.0 / (D as f32).sqrt(), 0.0, false);
    for i in 0..layers {
        let p = format!("blk.{i}");
        bd.add(format!("{p}.attn_norm.weight"), &[D], 0.2, 1.0, false);
        bd.add(format!("{p}.attn_q_a.weight"), &[q_rank, D], 0.2, 0.0, false);
        bd.add(format!("{p}.attn_q_a_norm.weight"), &[q_rank], 0.2, 1.0, false);
        bd.add(format!("{p}.attn_q_b.weight"), &[H * (DN + DR), q_rank], 0.2, 0.0, false);
        bd.add(format!("{p}.attn_kv_a_mqa.weight"), &[DC + DR, D], 0.2, 0.0, false);
        bd.add(format!("{p}.attn_kv_a_norm.weight"), &[DC], 0.2, 1.0, false);
        bd.add(format!("{p}.attn_k_b.weight"), &[H, DC, DN], 0.2, 0.0, false);
        bd.add(format!("{p}.attn_v_b.weight"), &[H, DV, DC], 0.2, 0.0, false);
        bd.add(format!("{p}.attn_output.weight"), &[D, H * DV], 0.2, 0.0, false);
        bd.add(format!("{p}.ffn_norm.weight"), &[D], 0.2, 1.0, false);
        if let (0, Some((gu, dn))) = (i, sc.dense) {
            bd.add(format!("{p}.ffn_gate.weight"), &[96, D], gu, 0.0, o.q8_experts);
            bd.add(format!("{p}.ffn_up.weight"), &[96, D], gu, 0.0, o.q8_experts);
            bd.add(format!("{p}.ffn_down.weight"), &[D, 96], dn, 0.0, o.q8_experts);
            continue;
        }
        bd.add(format!("{p}.ffn_gate_inp.weight"), &[E, D], 0.3, 0.0, false);
        let (g, u) = (bd.rand(E * IM * D, gate_up, 0.0), bd.rand(E * IM * D, gate_up, 0.0));
        if o.fused {
            let fused: Vec<f32> = (0..E).flat_map(|e| g[e * IM * D..(e + 1) * IM * D].iter().chain(&u[e * IM * D..(e + 1) * IM * D]).copied()).collect();
            bd.put(format!("{p}.ffn_gate_up_exps.weight"), &[E, 2 * IM, D], fused, o.q8_experts);
        } else {
            bd.put(format!("{p}.ffn_gate_exps.weight"), &[E, IM, D], g, o.q8_experts);
            bd.put(format!("{p}.ffn_up_exps.weight"), &[E, IM, D], u, o.q8_experts);
        }
        bd.add(format!("{p}.ffn_down_exps.weight"), &[E, D, IM], down, 0.0, o.q8_experts);
        bd.add(format!("{p}.ffn_gate_shexp.weight"), &[IM, D], sc.shared_gate_up, 0.0, o.q8_experts);
        bd.add(format!("{p}.ffn_up_shexp.weight"), &[IM, D], sc.shared_gate_up, 0.0, o.q8_experts);
        bd.add(format!("{p}.ffn_down_shexp.weight"), &[D, IM], sc.shared_down, 0.0, o.q8_experts);
    }
    let mut buf = Vec::new();
    let mut w = GgufWriter::new(&mut buf, &md, bd.specs)?;
    for b in &bd.blobs {
        w.write_tensor(b)?;
    }
    w.finish()?;
    Ok(buf)
}

fn write_tmp(tag: &str, bytes: &[u8]) -> Result<TmpPath> {
    let p = TmpPath::new("rustmlx_test", &format!("{tag}.gguf"));
    std::fs::write(&p, bytes).map_err(|e| rustmlx::Error::Io(format!("write temp gguf: {e}")))?;
    Ok(p)
}

fn logits(path: &TmpPath, dev: Device, ids: &[u32]) -> Result<Vec<u32>> {
    let m = Gguf::open(path, dev)?.load_model()?;
    let mut c = m.new_cache_with(KvCacheConfig::default())?;
    m.forward(ids, &mut c, false)?.to_bits()
}

const PROMPT: [u32; 11] = [3, 11, 27, 5, 42, 19, 8, 51, 7, 60, 2];

#[test]
fn mistral4_gguf_loads_and_is_gpu_cpu_0ulp() -> Result<()> {
    let p = write_tmp("m4_base", &build(Opts { fused: true, q8_experts: false, temp: Some(0.1) })?)?;
    let m = Gguf::open(&p, Device::Gpu)?.load_model()?;
    assert!(m.deepseek2.is_some());
    assert_eq!(m.config.attn_temp_scale, Some((0.1, 4)));
    let g = logits(&p, Device::Gpu, &PROMPT)?;
    let c = logits(&p, Device::Cpu, &PROMPT)?;
    assert_eq!(g, c, "mistral4 prefill GPU != CPU");
    Ok(())
}

#[test]
fn mistral4_fused_q8_experts_gpu_cpu_0ulp() -> Result<()> {
    let p = write_tmp("m4_q8", &build(Opts { fused: true, q8_experts: true, temp: Some(0.1) })?)?;
    assert_eq!(logits(&p, Device::Gpu, &PROMPT)?, logits(&p, Device::Cpu, &PROMPT)?, "mistral4 Q8_0 experts GPU != CPU");
    Ok(())
}

#[test]
fn mistral4_temperature_changes_logits_only_past_its_length_and_chunks_exactly() -> Result<()> {
    let with = write_tmp("m4_t", &build(Opts { fused: true, q8_experts: false, temp: Some(0.5) })?)?;
    let none = write_tmp("m4_t0", &build(Opts { fused: true, q8_experts: false, temp: Some(0.0) })?)?;
    // positions 0..4 are below the length: identical; longer prompts differ
    assert_eq!(logits(&with, Device::Cpu, &PROMPT[..4])?, logits(&none, Device::Cpu, &PROMPT[..4])?);
    assert_ne!(logits(&with, Device::Cpu, &PROMPT)?, logits(&none, Device::Cpu, &PROMPT)?);
    // chunked prefill straddling the length equals one shot
    let m = Gguf::open(&with, Device::Gpu)?.load_model()?;
    let mut one = m.new_cache_with(KvCacheConfig::default())?;
    let a = m.forward(&PROMPT, &mut one, true)?.to_bits()?;
    let mut ch = m.new_cache_with(KvCacheConfig::default())?;
    m.forward(&PROMPT[..3], &mut ch, true)?;
    m.forward(&PROMPT[3..9], &mut ch, true)?;
    let b = m.forward(&PROMPT[9..], &mut ch, true)?.to_bits()?;
    assert_eq!(a, b, "chunked prefill != one shot with the temperature");
    Ok(())
}

#[test]
fn mistral4_absent_temperature_key_defaults_to_the_hf_beta() -> Result<()> {
    let p = write_tmp("m4_def", &build(Opts { fused: true, q8_experts: false, temp: None })?)?;
    let m = Gguf::open(&p, Device::Cpu)?.load_model()?;
    // beta 0.1 from the HF `llama_4_scaling_beta`, floor = original_max_position_embeddings
    assert_eq!(m.config.attn_temp_scale, Some((0.1, 8192)));
    Ok(())
}

#[test]
fn mistral4_fused_gate_up_equals_split_gate_and_up_bit_for_bit() -> Result<()> {
    for q8 in [false, true] {
        let f = write_tmp("m4_fused", &build(Opts { fused: true, q8_experts: q8, temp: Some(0.1) })?)?;
        let s = write_tmp("m4_split", &build(Opts { fused: false, q8_experts: q8, temp: Some(0.1) })?)?;
        assert_eq!(logits(&f, Device::Gpu, &PROMPT)?, logits(&s, Device::Gpu, &PROMPT)?, "q8={q8}");
    }
    Ok(())
}

fn with_media(path: &TmpPath, dev: Device) -> Result<rustmlx::nn::LlamaModel> {
    let mut m = Gguf::open(path, dev)?.load_model()?;
    m.media = Some(std::sync::Arc::new(rustmlx::vision::media::MediaStore::new(9, 1 << 24)));
    Ok(m)
}

fn image_ids(m: &rustmlx::nn::LlamaModel, key: u8, n: usize) -> Result<Vec<u32>> {
    let rows: Vec<f32> = (0..n * D).map(|i| ((i * 7 + key as usize * 13) % 17) as f32 * 0.05 - 0.4).collect();
    let embeds = rustmlx::Array::from_slice(&rows, &[n, D], m.device)?;
    let store = m.media.as_ref().ok_or_else(|| rustmlx::Error::Internal("no store".into()))?;
    Ok(store.get_or_encode([key; 32], || Ok(rustmlx::vision::ImageEmbedding { embeds, nx: n, ny: 1 }))?.token_ids())
}

#[test]
fn mistral4_image_rows_replace_the_embedding_and_stay_exact() -> Result<()> {
    let p = write_tmp("m4_img", &build(Opts { fused: true, q8_experts: false, temp: Some(0.1) })?)?;
    let run = |dev: Device| -> Result<(Vec<u32>, Vec<u32>)> {
        let m = with_media(&p, dev)?;
        let ids = [vec![3u32, 11], image_ids(&m, 1, 5)?, vec![27, 5, 42]].concat();
        let mut c = m.new_cache_with(KvCacheConfig::default())?;
        let one = m.forward(&ids, &mut c, true)?.to_bits()?;
        // prefill + decode == the same prompt in one call
        let mut c2 = m.new_cache_with(KvCacheConfig::default())?;
        m.forward(&ids[..ids.len() - 1], &mut c2, true)?;
        let dec = m.forward(&ids[ids.len() - 1..], &mut c2, true)?.to_bits()?;
        Ok((one, dec))
    };
    let (g, gd) = run(Device::Gpu)?;
    let (c, _) = run(Device::Cpu)?;
    assert_eq!(g, c, "image prompt GPU != CPU");
    assert_eq!(g, gd, "prefill + decode != one shot");
    // the image rows matter: the same prompt with other rows differs
    let m = with_media(&p, Device::Cpu)?;
    let a = [vec![3u32, 11], image_ids(&m, 1, 5)?].concat();
    let b = [vec![3u32, 11], image_ids(&m, 2, 5)?].concat();
    let (la, lb) = (m.forward(&a, &mut m.new_cache_with(KvCacheConfig::default())?, true)?.to_bits()?, m.forward(&b, &mut m.new_cache_with(KvCacheConfig::default())?, true)?.to_bits()?);
    assert_ne!(la, lb);
    Ok(())
}

/// SwiGLU outputs beyond the half range (Mistral Small 4 has them on real text): the T1 tile kernels
/// stage a down projection's input in half and turn them into inf / NaN, so the model runs every down
/// projection (routed experts, shared expert, dense layer) on the Exact f32 schedule. Fast then agrees
/// with Exact; without the switch it does not.
fn overflow_case(tag: &str, sc: Scales) -> Result<()> {
    let p = write_tmp(tag, &build_scaled(Opts { fused: true, q8_experts: true, temp: Some(0.1) }, sc)?)?;
    let ids: Vec<u32> = (0..96u32).map(|i| (i * 31 + 7) % 64).collect();
    let run = |fast: bool, exact_down: bool| -> Result<Vec<f32>> {
        let mut m = Gguf::open(&p, Device::Gpu)?.load_model()?;
        if let Some(ds) = m.deepseek2.as_mut() {
            ds.config.exact_moe_down = exact_down;
        }
        if fast {
            m.exec_mode = rustmlx::ExecMode::Fast;
        }
        m.forward(&ids, &mut m.new_cache_with(KvCacheConfig::default())?, true)?.to_vec()
    };
    let exact = run(false, true)?;
    assert!(exact.iter().all(|x| x.is_finite()), "{tag}: Exact is not finite");
    let fixed = run(true, true)?;
    assert!(fixed.iter().all(|x| x.is_finite()), "{tag}: Fast with the exact down projections is not finite");
    let d = fixed.iter().zip(&exact).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    let m = exact.iter().fold(0.0f32, |m, x| m.max(x.abs()));
    assert!(d <= 2e-2 * m.max(1.0), "{tag}: Fast vs Exact: {d} (max {m})");
    let broken = run(true, false)?;
    assert!(broken.iter().any(|x| !x.is_finite()), "{tag}: expected the half-staged down projection to overflow");
    Ok(())
}

#[test]
fn mistral4_swiglu_outputs_past_half_range_stay_finite_under_fast() -> Result<()> {
    overflow_case("m4_big_routed", Scales { gate_up: 300.0, down: 0.0005, ..Scales::default() })
}

#[test]
fn mistral4_shared_expert_swiglu_past_half_range_stays_finite_under_fast() -> Result<()> {
    overflow_case("m4_big_shared", Scales { shared_gate_up: 300.0, shared_down: 0.0005, ..Scales::default() })
}

#[test]
fn mistral4_dense_leading_layer_swiglu_past_half_range_stays_finite_under_fast() -> Result<()> {
    overflow_case("m4_big_dense", Scales { dense: Some((300.0, 0.0005)), ..Scales::default() })
}

/// A Pixtral projector belongs to Mistral Small 4 alone, not to every MLA model of the same width:
/// a `deepseek2` file is refused as the wrong architecture, a `mistral4` one gets as far as the width
/// check (the tiny projector's 48 against this model's 64).
#[test]
fn pixtral_projector_attaches_to_mistral4_only() -> Result<()> {
    let tok = rustmlx::tokenizer::Tokenizer::from_file(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/mistral4_tiny/tokenizer.json"))?;
    let mm = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/pixtral_tiny/mmproj.gguf");
    let mut errs = Vec::new();
    for arch in ["deepseek2", "mistral4"] {
        let p = write_tmp(&format!("m4_attach_{arch}"), &build_scaled(Opts { fused: true, q8_experts: false, temp: Some(0.1) }, Scales { arch, ..Scales::default() })?)?;
        let mut m = Gguf::open(&p, Device::Cpu)?.load_model()?;
        errs.push(rustmlx::vision::attach(&mut m, &tok, &mm, rustmlx::ExecMode::Exact, (None, None)).err().map(|e| e.to_string()).unwrap_or_default());
    }
    assert!(errs[0].contains("does not belong to this model architecture"), "{}", errs[0]);
    assert!(errs[1].contains("projector output width 48 != model hidden size 64"), "{}", errs[1]);
    Ok(())
}

/// A `mistral4` file without `rope.scaling.original_context_length` means 8192 (the model's YaRN
/// original length and the temperature bucket), not a failed load or the 1M training context; any
/// other DeepSeek2-family file takes the query temperature only from its own keys.
#[test]
fn mistral4_temperature_defaults_and_other_deepseek2_files() -> Result<()> {
    let o = Opts { fused: true, q8_experts: false, temp: None };
    let m4 = write_tmp("m4_noorig", &build_scaled(o, Scales { drop_keys: &["rope.scaling.original_context_length"], ..Scales::default() })?)?;
    let m = Gguf::open(&m4, Device::Cpu)?.load_model()?;
    assert_eq!(m.config.attn_temp_scale, Some((0.1, 8192)));
    assert!(matches!(m.config.rope_scaling, rustmlx::rope::Scaling::Yarn { original_max_position_embeddings, .. } if original_max_position_embeddings == 8192.0), "{:?}", m.config.rope_scaling);
    // another architecture of the family: no keys, no scale; with keys, the scale
    let ds = write_tmp("m4_ds_none", &build_scaled(o, Scales { arch: "deepseek2", ..Scales::default() })?)?;
    assert_eq!(Gguf::open(&ds, Device::Cpu)?.load_model()?.config.attn_temp_scale, None);
    let ds = write_tmp("m4_ds_keys", &build_scaled(Opts { temp: Some(0.5), ..o }, Scales { arch: "deepseek2", ..Scales::default() })?)?;
    assert_eq!(Gguf::open(&ds, Device::Cpu)?.load_model()?.config.attn_temp_scale, Some((0.5, 4)));
    Ok(())
}

/// The YaRN attention scale follows the file's `yarn_log_multiplier` (0.1 x `mscale_all_dim`) and
/// `attn_factor`, as the reference computes `mscale = attn_factor * (1 + log_mul * ln(factor))`; a
/// V2-Lite style 0.0707 differs from the default 0.1, and the default keeps its old bits.
#[test]
fn yarn_attention_scale_follows_the_files_log_multiplier() -> Result<()> {
    let o = Opts { fused: true, q8_experts: false, temp: None };
    let scale = |tag: &str, sc: Scales| -> Result<f32> {
        let p = write_tmp(tag, &build_scaled(o, sc)?)?;
        Ok(Gguf::open(&p, Device::Cpu)?.model_config()?.deepseek2.map_or(f32::NAN, |d| d.attn_scale))
    };
    let base = 1.0f64 / ((DN + DR) as f64).sqrt();
    let want = |lm: f64, af: f64| (base * (af * (1.0 + lm * 128.0f64.ln())).powi(2)) as f32;
    for (lm, af) in [(0.1f32, None), (0.0707, None), (0.1, Some(1.2f32)), (0.0, None)] {
        let got = scale("m4_yarn", Scales { log_mul: lm, attn_factor: af, ..Scales::default() })?;
        let w = want(f64::from(lm), af.map_or(1.0, f64::from));
        assert!((got - w).abs() <= 1e-6 * w, "log_mul {lm} attn_factor {af:?}: {got} vs {w}");
    }
    // no key at all: 0.1, bit-identical to the former constant for attn_factor 1
    let got = scale("m4_yarn_nokey", Scales { drop_keys: &["rope.scaling.yarn_log_multiplier"], ..Scales::default() })?;
    assert_eq!(got.to_bits(), want(0.1, 1.0).to_bits());
    Ok(())
}
